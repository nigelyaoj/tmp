"""Compare the GPU CCGA state machine with the unchanged reference generator."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from causal_population.inference import load_policy
from ofm_benchmark.catalog import cases, load
from ofm_benchmark import highdim_reference as reference
from ofm_benchmark.highdim_backends import objective as native_objective

from .search import GPUPolicy, prepare_random_plan, run_search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--dimensions",type=int,nargs="+",default=[500,1000])
    parser.add_argument("--functions",type=int,nargs="+",default=list(range(1,25)))
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    records = []
    for d in args.dimensions:
        for fid in args.functions:
            official = next(g for g in cases(load(),"highdim")
                            if (g[0]["suite"],g[0]["function"],g[0]["dimension"]) == ("bbob",fid,d))
            budgets = [100,200,300,400,2*d+400] if fid == 1 else [2*d+400]
            for budget in budgets:
                group = [{**c,"budget":budget} for c in official]
                with native_objective(args.assets,"bbob",fid,1,d,device) as (problem,backend):
                    original_eval = problem.eval_many
                    reference_x, reference_y = hashlib.sha256(),hashlib.sha256()
                    def score_cpu(points):
                        values = original_eval(points)
                        reference_x.update(np.ascontiguousarray(points).tobytes())
                        reference_y.update(np.ascontiguousarray(values).tobytes())
                        return values
                    def propose_cpu(requests):
                        result = []
                        for r in requests:
                            child = r.parent*.8
                            child[::2] = r.parent[::2]
                            result.append(child)
                        return result
                    problem.eval_many = score_cpu
                    expected = reference.run_cases(group,[problem]*20,propose_cpu)
                    problem.eval_many = original_eval
                    class ReferenceAdapter:
                        evaluations = 0
                        optimum = problem.optimum
                        def __call__(self,points):
                            self.evaluations += len(points)
                            return torch.as_tensor(original_eval(points.cpu().numpy()),device=device)
                    def propose_gpu(parent,fitness,noise):
                        child = parent*.8
                        child[:,::2] = parent[:,::2]
                        return child
                    actual_x, actual_y = hashlib.sha256(),hashlib.sha256()
                    def trace(visit,kind,points,values):
                        actual_x.update(points.cpu().numpy().tobytes())
                        actual_y.update(values.cpu().numpy().tobytes())
                    plan = prepare_random_plan(group,device)
                    actual = run_search(group,plan,ReferenceAdapter(),propose_gpu,amp_dtype="float32",trace=trace)
                    exact = reference_x.digest()==actual_x.digest() and reference_y.digest()==actual_y.digest()
                    exact = exact and all(all(row[k]==got[k] for k in row) for row,got in zip(expected,actual.rows))
                    record = dict(dimension=d,function=fid,budget=budget,repeats=20,exact=exact,
                                  points_sha256=actual_x.hexdigest(),fitness_sha256=actual_y.hexdigest())
                    records.append(record)
                    (args.out/f"d{d}_f{fid:02}_b{budget}.json").write_text(json.dumps(record,indent=2))
                    print(json.dumps(record),flush=True)
                    if not exact:
                        raise AssertionError(f"GPU search differs: {record}")
                    del plan
    # Isolate the GPU proposal math at the same model batch shape and RNG stream.
    model,_ = load_policy(args.checkpoint,device="cuda:0")
    official = next(g for g in cases(load(),"highdim")
                    if (g[0]["suite"],g[0]["function"],g[0]["dimension"]) == ("bbob",10,1000))
    with native_objective(args.assets,"bbob",10,1,1000,device) as (p,_):
        requests = []
        for c in official:
            state = reference.search(c,p.lower_bounds,p.upper_bounds)
            x = next(state)
            x = state.send(p.eval_many(x))
            requests.append(state.send(p.eval_many(x)))
        expected = np.stack(reference.predict(model,requests))
        noise = np.stack([np.random.default_rng(r.seed).standard_normal((100,100)) for r in requests])
        proposer = GPUPolicy(model,20)
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            actual = proposer(torch.as_tensor(np.stack([r.parent for r in requests]),device=device),
                              torch.as_tensor(np.stack([r.fitness for r in requests]),device=device),
                              torch.as_tensor(noise,device=device)).cpu().numpy()
        delta = np.abs(actual-expected)
        proposal = dict(exact=bool(np.array_equal(actual,expected)),max_abs=float(delta.max()),
                        changed=int(np.count_nonzero(delta)),coordinates=int(delta.size))
        if not proposal["exact"]:
            raise AssertionError(f"GPU proposal requires review: {proposal}")
    summary = dict(state_machine_checks=len(records),all_exact=True,proposal=proposal,records=records)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!="records"}),flush=True)


if __name__ == "__main__":
    main()
