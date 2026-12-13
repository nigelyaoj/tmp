"""Run the archived BF16 policy with twenty GPU-resident BBOB repeats."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from causal_population.inference import load_policy
from ofm_benchmark.catalog import cases, load
from ofm_benchmark.highdim_backends import objective as native_objective
from ofm_benchmark.runner import validate, write_json

from .objective import build_objective
from .search import GPUPolicy, prepare_random_plan, run_search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--dimension",type=int,choices=(500,1000,3000,5000),required=True)
    parser.add_argument("--function",type=int,default=10)
    parser.add_argument("--repeats",type=int,default=20)
    parser.add_argument("--budget",type=int,help="Explicit short-budget validation only; default 100*D")
    args = parser.parse_args()
    run_problem(args)


def run_problem(args, *, model_bundle=None) -> None:
    if not 1 <= args.repeats <= 20 or not 1 <= args.function <= 24:
        parser.error("Expected 1..20 repeats and BBOB F1..F24")
    args.out.mkdir(parents=True,exist_ok=True)
    group = next(g[:args.repeats] for g in cases(load(),"highdim")
                 if (g[0]["suite"],g[0]["function"],g[0]["dimension"]) == ("bbob",args.function,args.dimension))
    if args.budget is not None:
        group = [{**c,"budget":args.budget} for c in group]
    sources = Path(__file__).parent
    config = dict(checkpoint=str(args.checkpoint),cases=group,policy_batch=args.repeats,
                  noise="archived NumPy per-visit PCG64; preloaded FP64 on GPU",
                  objective="FP64 GPU; context rotation plus active-coordinate increments",
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources.glob("*.py"))})
    if (args.out/"config.json").exists() and json.loads((args.out/"config.json").read_text()) != config:
        raise ValueError("Output configuration differs; use a new output directory")
    write_json(args.out/"config.json",config)
    if (args.out/"summary.json").exists():
        print((args.out/"summary.json").read_text())
        return
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    start = time.perf_counter()
    if model_bundle is None:
        model, model_config = load_policy(args.checkpoint, device=device)
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start
    else:
        model, model_config = model_bundle
        load_seconds = 0.0
    print(json.dumps(dict(event="loaded", seconds=load_seconds, gpu=torch.cuda.get_device_name(),
                          amp=model_config.train.amp_dtype, reused_model=model_bundle is not None)), flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    objective = build_objective(args.assets,args.function,args.dimension,device)
    plan = prepare_random_plan(group,device)
    policy = GPUPolicy(model,len(group))
    torch.cuda.synchronize()
    setup_seconds = time.perf_counter()-start
    print(json.dumps(dict(event="prepared",seconds=setup_seconds,noise_bytes=plan.noise.nbytes,
                          allocated_gib=torch.cuda.memory_allocated()/2**30)),flush=True)
    history = []
    def progress(record):
        history.append(record)
        write_json(args.out/"history.json",history)
        print(json.dumps(dict(event="progress",**record)),flush=True)
    result = run_search(group,plan,objective,policy,amp_dtype=model_config.train.amp_dtype,progress=progress)
    start = time.perf_counter()
    with native_objective(args.assets,"bbob",args.function,1,args.dimension,device) as (reference,_):
        cpu_winners = reference.eval_many(result.winners)
    diagnostic_seconds = time.perf_counter()-start
    best = np.array([row["best_raw"] for row in result.rows])
    tolerance = 1e-10+1e-10*np.abs(cpu_winners-objective.optimum)
    if not np.all(np.abs(best-cpu_winners) <= tolerance):
        raise ValueError("Final GPU incumbents disagree with their archived CPU-reference scores")
    rows = []
    for case,row,cpu in zip(group,result.rows,cpu_winners):
        validate(case,row)
        rows.append({**case,**row,"cpu_winner_raw":float(cpu),
                     "final_regret":max(0.,row["best_raw"]-objective.optimum)})
    write_json(args.out/"per_run.json",rows)
    np.save(args.out/"winners.npy",result.winners)
    with (args.out/"per_run.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(dimension=args.dimension,function=args.function,repeats=len(rows),
                   budget_per_repeat=group[0]["budget"],load_seconds=load_seconds,
                   setup_seconds=setup_seconds,search_seconds=result.elapsed_seconds,
                   end_to_end_seconds=setup_seconds+result.elapsed_seconds,
                   diagnostic_seconds=diagnostic_seconds,stage_seconds=result.stage_seconds,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                   objective_qualification=objective.qualification,
                   final_cpu_check_max_error=float(np.max(np.abs(best-cpu_winners))),
                   mean_regret=float(np.mean([r["final_regret"] for r in rows])),
                   mean_cpu_regret=float(np.mean(cpu_winners-objective.optimum)))
    write_json(args.out/"summary.json",summary)
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
