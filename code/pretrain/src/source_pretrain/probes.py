"""Fixed, held-out teacher-forced and stage-anchored closed-loop probes."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

from bbob_history.manifest import load_manifest
from causal_population.data import FullTrajectoryDataset
from causal_population.inference import CausalOptimizer
from causal_population.loss import accepted_gaussian_terms
from .common import append_json
from .common import rng_state, restore_rng
from causal_population.precision import configure_precision, QKNormProbe


def objective_suite(collection_root):
    collection_root = Path(collection_root)
    sys.path.insert(0, str(collection_root))
    from collection.common import CollectionConfig, source_environment, load_module
    c = CollectionConfig.load(collection_root / "configs/collection.json")
    source_environment(c)
    return load_module("_ablation_heldout_suite", Path(c.bundle_root) / "problem_catalog/sharded_suite.py")


@torch.no_grad()
def heldout_probe(model, config, settings, project, out, step, epoch, device, weights_path=None):
    saved_rng = rng_state(device)
    training = model.training
    started = time.monotonic()
    source = None
    qk_probe = None
    try:
        configure_precision(config.train.amp_dtype)
        model.eval()
        qk_probe = QKNormProbe(model)
        from dataclasses import replace
        manifest = load_manifest(Path(project) / settings["validation_manifest"])
        manifest = replace(manifest, runs=tuple(replace(r, path=str(Path(project)/Path(r.path).name)) for r in manifest.runs))
        source = FullTrajectoryDataset(manifest, config)
        heldout = set(settings["heldout_ids"])
        if not all(r.function_id in heldout for r in manifest.runs):
            raise ValueError("Validation manifest is not the frozen held-out set")
        totals, by_dim, by_history, by_stage = np.zeros(4), {}, {}, {}
        route_dim, route_stage = {}, {}
        lookup = {}
        for index, record in enumerate(manifest.runs):
            lookup[record.function_id, record.dim] = index
            sample = source[index]
            for generation in settings["validation_generations"]:
                for requested_h in settings["validation_history_lengths"]:
                    start = max(0, generation - requested_h + 1)
                    x = sample["x"][start:generation+1][None].to(device)
                    y = sample["y"][start:generation+1][None].to(device)
                    dim = sample["true_dim"][None].to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                        enabled=device.type == "cuda" and config.train.amp_dtype == 'bf16'):
                        pred = model(x, y, dim, collect_moe_stats=True)
                    if 'moe_stats' in pred:
                        loads=pred['moe_stats']['selected_count'].detach().double().sum(0).cpu().numpy()
                        for table,key in [(route_dim,str(record.dim)),(route_stage,str(generation//33))]:
                            table.setdefault(key,np.zeros_like(loads));table[key]+=loads
                    pred = {k: pred[k][:, -1:] for k in
                            ("relative_mean", "relative_log_var", "delta_scale")}
                    target = sample["delta"][generation:generation+1][None].to(device)
                    accepted = sample["accepted"][generation:generation+1][None].to(device)
                    _, _, terms = accepted_gaussian_terms(pred, target, accepted, dim)
                    values = np.array([float(terms[k]) for k in
                        ("nll_sum", "coordinate_count", "relative_error2_sum", "relative_std_sum")])
                    totals += values
                    for table, key in [(by_dim, str(record.dim)), (by_history, "H"+str(requested_h)),
                                       (by_stage, str(generation//33))]:
                        table.setdefault(key, np.zeros(4))
                        table[key] += values
        def summarize(values):
            nll, count, error, std = values
            return {"nll": nll/count if count else None,
                    "relative_rmse": np.sqrt(error/count) if count else None,
                    "predicted_std": std/count if count else None, "coordinate_count": count}
        qk_norms = qk_probe.close()
        row = {"global_step": step, "source_epoch": epoch, "weights_path":str(weights_path) if weights_path else None, **summarize(totals),
               "attention_qk_norm_by_layer": qk_norms,
               "attention_qk_norm_scope": "per-head projection norm on frozen teacher-forced probes; before RoPE",
               "by_dimension": {k:summarize(v) for k,v in by_dim.items()},
               "by_history": {k:summarize(v) for k,v in by_history.items()},
               "by_stage": {k:summarize(v) for k,v in by_stage.items()},
               "heldout_problems": len(heldout), "seconds": time.monotonic()-started,
               "validation_domain":settings.get("validation_domain", "diverse problems outside both training sets; related held-out trajectories not yet collected"),
               "route_fraction_by_dimension":{k:(v/max(v.sum(),1)).tolist() for k,v in route_dim.items()},
               "route_fraction_by_stage":{k:(v/max(v.sum(),1)).tolist() for k,v in route_stage.items()},
               "probe_is_final_bbob_test": False}
        append_json(Path(out) / "validation.jsonl", row)
        if not settings.get("closed_loop_ids"):
            return row
        if settings.get("probe_suite") == "analytic_transfer_v1":
            from .analytic_probe import AnalyticSuite
            suite = AnalyticSuite()
        else:
            suite = objective_suite(settings["collection_root"])
        loop_started = time.monotonic()
        all_results = []
        for uid in settings["closed_loop_ids"]:
            if uid not in heldout:
                raise ValueError("Closed-loop probe leaked a training problem")
            for dimension in settings["closed_loop_dimensions"]:
                sample = source[lookup[uid, dimension]]
                for generation in settings["closed_loop_generations"]:
                    problem = suite.get_problem(uid, dimension=dimension, instance=1)
                    policy = CausalOptimizer(model, seed=settings["closed_loop_seed"] + uid*1000 + dimension*10 + generation,
                                             amp_dtype=config.train.amp_dtype)
                    policy.reset(sample["x"][generation, :, :dimension], sample["y"][generation])
                    initial_best = float(policy.y.min())
                    horizon = min(settings["closed_loop_steps"], 98-generation)
                    accepted = repairs = candidate_fes = 0
                    curve = []
                    for offset in range(horizon):
                        proposal = policy.ask()
                        repairs += policy.last_diagnostics["boundary_coordinates"]
                        # Reuse the exact problem definition and original physical bounds.
                        points = problem.bounds.lb + (proposal.cpu().numpy().astype(np.float64)+1)*.5*(problem.bounds.ub-problem.bounds.lb)
                        fitness = torch.as_tensor(np.asarray(problem(points), dtype=np.float64), device=device)
                        result = policy.tell(fitness)
                        accepted += int(result.accepted.sum()); candidate_fes += proposal.shape[0]
                        curve.append({"generation": offset+1, "candidate_fes": candidate_fes,
                                      "best_fitness": float(result.y.min())})
                    teacher_final = float(sample["y"][generation+horizon].min())
                    final_best = float(policy.y[policy.alive_mask].min())
                    all_results.append({"uid":uid, "dimension":dimension, "start_generation":generation,
                        "history_at_start":1, "steps":horizon, "initial_best":initial_best,
                        "final_best":final_best, "teacher_final_best":teacher_final,
                        "improvement":initial_best-final_best, "beats_teacher":final_best<teacher_final,
                        "acceptance_fraction":accepted/max(candidate_fes,1),
                        "boundary_repair_fraction":repairs/max(dimension*candidate_fes,1),
                        "final_population_scale":float(policy.x[policy.alive_mask].std(0,unbiased=False).mean()), "curve":curve})
                    del policy, result
        def aggregate(items):
            return {"teacher_win_fraction":sum(x['beats_teacher'] for x in items)/len(items),
                    "accepted_fraction":float(np.mean([x['acceptance_fraction'] for x in items])),
                    "boundary_repair_fraction":float(np.mean([x['boundary_repair_fraction'] for x in items])),
                    "final_population_scale":float(np.mean([x['final_population_scale'] for x in items]))}
        append_json(Path(out) / "closed_loop.jsonl", {
            "global_step":step, "source_epoch":epoch, "seconds":time.monotonic()-loop_started,
            "weights_path":str(weights_path) if weights_path else None,
            "runs":len(all_results), "results":all_results,
            **aggregate(all_results),
            "by_dimension":{str(d):aggregate([x for x in all_results if x['dimension']==d]) for d in settings['closed_loop_dimensions']},
            "by_stage":{str(g):aggregate([x for x in all_results if x['start_generation']==g]) for g in settings['closed_loop_generations']},
            "note":"Small held-out probe, not the final BBOB test; teacher-state start is quantized float32."})
        return row
    finally:
        if qk_probe is not None:
            qk_probe.close()
        if source is not None:
            source.close()
        model.train(training)
        restore_rng(saved_rng, device)


def evaluate(model,config,probe_root,events,out,step,epoch,milestone,device):
    """Keep the frozen 512M protocol; publish every case and its curve."""
    from .common import json_hash, write_json
    from .probe_validation import validate_corpus
    probe_root=Path(probe_root)
    corpus_sha256=json_hash(json.loads((probe_root/'array_hashes.json').read_text()))
    run_path=Path(out)/'run.json'
    run=json.loads(run_path.read_text()) if run_path.exists() else {}
    previous_path=Path(out)/'last_probe_cases.json'
    previous=json.loads(previous_path.read_text()) if previous_path.exists() else None
    if run.get('probe_corpus_sha256',corpus_sha256)!=corpus_sha256:
        raise ValueError('Diagnostic corpus differs from the one used to start this run')
    if previous and previous.get('probe_corpus_sha256',corpus_sha256)!=corpus_sha256:
        raise ValueError('Diagnostic corpus differs from the previous milestone')
    validate_corpus(probe_root,expect_corpus_sha256=corpus_sha256)
    settings={'validation_manifest':'manifest.json','heldout_ids':[-1,-2,-3],
              'validation_generations':[0,33,66,90],'validation_history_lengths':[1,8],
              'closed_loop_ids':[-1,-2,-3],'closed_loop_dimensions':list(range(10,101,10)),
              'closed_loop_generations':[0,66],'closed_loop_steps':20,'closed_loop_seed':20261026,
              'probe_suite':'analytic_transfer_v1',
              'validation_domain':'Fixed rotated analytical transfer diagnostics; not BBOB and never training data.'}
    row=heldout_probe(model,config,settings,probe_root,out,step,epoch,device)
    row.pop('global_step');row.pop('source_epoch')
    events.emit('validation',step,epoch,milestone=milestone,probe_corpus_sha256=corpus_sha256,**row)
    with (Path(out)/'closed_loop.jsonl').open() as f:
        for line in f: latest=json.loads(line)
    def key(r):return f"{r['uid']}_{r['dimension']}_{r['start_generation']}"
    if previous and 'probe_corpus_sha256' not in previous:
        previous=None  # Earlier releases recorded no corpus identity for this comparison.
    old={key(r):r for r in previous['results']} if previous else {}
    ratios=[];improved=regressed=tied=0
    for r in latest['results']:
        if key(r) in old:
            before=old[key(r)]['final_best'];after=r['final_best']
            ratio=(after+1e-30)/(before+1e-30)
            r['previous_final_best']=before;r['ratio_to_previous']=ratio
            r['log10_ratio_to_previous']=float(np.log10(max(ratio,1e-300)))
            ratios.append(r['log10_ratio_to_previous'])
            tolerance=1e-12*max(abs(before),abs(after),1e-30)
            improved+=after<before-tolerance;regressed+=after>before+tolerance;tied+=abs(after-before)<=tolerance
    latest.pop('global_step');latest.pop('source_epoch')
    latest['model_beats_teacher_fraction']=latest.pop('teacher_win_fraction')
    latest['comparison_to_previous']={'available':bool(previous),'improved':int(improved),'regressed':int(regressed),
        'tied':int(tied),'median_log10_ratio':float(np.median(ratios)) if ratios else None,
        'worst_log10_ratio':max(ratios) if ratios else None}
    latest['milestone']=milestone
    latest['probe_corpus_sha256']=corpus_sha256
    events.emit('closed_loop',step,epoch,**latest)
    write_json(previous_path,latest)
    return {'runs':latest['runs'],'milestone':milestone,'probe_corpus_sha256':corpus_sha256}
