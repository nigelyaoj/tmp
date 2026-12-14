"""Compare per-request GPU scoring and end-to-end searches to the original IOH runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from . import METHODS
from .search import Audit, Scorer, build_problem, search


def check(objective, method: str, seeds: list[int], budget: int, folder: Path,
          pom_device: str = "cuda:0") -> list[dict]:
    d, f = objective.dimension, objective.function
    traces = []
    for seed in seeds:
        path = folder / f"d{d}_f{f:02}_{method}_s{seed}_b{budget}.npz"
        with np.load(path, allow_pickle=False) as file:
            traces.append({k:file[k] for k in file.files})
    audit = Audit()
    result = search(objective, method, seeds, budget, audit=audit, pom_device=pom_device)
    meta = [json.loads(str(row["metadata"])) for row in traces]
    for lane, row in enumerate(traces):
        for key, value in [
            ("initial", audit.initial[lane]), ("groups", [v.indices[lane] for v in audit.groups]),
            ("seeds", [v.seeds[lane] for v in audit.groups]),
            ("group_budgets", [v.budget for v in audit.groups]), ("counts", result.counts)]:
            if not np.array_equal(row[key], value):
                raise AssertionError(f"{key} differs for {method} D{d} F{f} lane {lane}")
    # Score exactly the original points, including their original group contexts.
    scorer = Scorer(objective, True)
    native = np.stack([row["fitness"] for row in traces])
    x = np.stack([row["initial"] for row in traces])
    active = np.stack([row["active"] for row in traces])
    scored = [scorer.evaluate(torch.as_tensor(x, device=scorer.device))]
    size = x.shape[1]
    ids = np.arange(len(seeds))
    indices = native[:, :size].argmin(axis=1)
    best = native[ids, indices]
    context = x[ids, indices].copy()
    offset = 0
    for group in audit.groups:
        scorer.begin(torch.as_tensor(context,device=scorer.device), group.indices)
        points = active[:, offset:offset+group.budget]
        scored.append(scorer.candidates(torch.from_numpy(points)))
        y = native[:, size+offset:size+offset+group.budget]
        indices = y.argmin(axis=1)
        better = y[ids, indices] < best
        update = points[ids, indices]
        context[ids[better,None],group.indices[better]] = update[better]
        best = np.minimum(best, y[ids,indices])
        offset += group.budget
    if scorer.physical != budget*len(seeds) or not bool(scorer.valid):
        raise ValueError("Native replay lost requests or returned invalid values")
    scored = torch.cat(scored, dim=1).cpu().numpy()
    actual = np.concatenate(audit.proposals, axis=1)
    actual_fitness = np.concatenate(audit.scores, axis=1)
    rows = []
    for i, (info, end) in enumerate(zip(meta, result.rows)):
        tol = 1e-10+1e-10*np.abs(native[i]-info["optimum"])
        ratio = float(np.max(abs(native[i]-scored[i])/tol))
        dx = float(np.max(abs(active[i]-actual[i])))
        endpoint_ratio = abs(end["best_raw"]-info["best"])/(1e-10+1e-10*abs(info["best"]-info["optimum"]))
        same_best_fe = end["best_fe"] == info["best_fe"]
        same_ledger = (end["FE"] == info["budget"] and end["groups_processed"] == info["groups_processed"]
                       and end["cycles_started"] == info["cycles_started"] and end["optimum"] == info["optimum"])
        trajectory_ratio = float(np.max(abs(actual_fitness[i]-native[i])/tol))
        row = dict(dimension=d, function=f, method=method, seed=seeds[i], FE=budget, scoring=end["scoring"],
                   groups=len(audit.groups), original_sha256=info["trace_hash"],
                   original_seconds=info["seconds"], original_best=info["best"], fast_best=end["best_raw"],
                   fast_batch_seconds=result.seconds, batch_size=len(seeds),
                   max_replay_error_ratio=ratio, max_coordinate_error=dx,
                   max_trajectory_score_error_ratio=trajectory_ratio,
                   endpoint_error_ratio=endpoint_ratio, full_rescore_error_ratio=end["error_over_tolerance"],
                   same_best_fe=same_best_fe, same_plan_and_ledger=same_ledger,
                   passed=bool(same_ledger and same_best_fe and ratio <= 1 and endpoint_ratio <= 1
                               and trajectory_ratio <= 1 and dx <= 1e-8))
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[500,1000])
    parser.add_argument("--functions", type=int, nargs="+", default=list(range(1,25)))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1,2])
    parser.add_argument("--budget", type=int, default=837)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--pom-device", choices=["cuda:0","cpu"], default="cuda:0")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    failed = 0
    for d in args.dimensions:
        for f in args.functions:
            objective = build_problem(d, f, args.out/"build")
            for m in args.methods:
                name = f"d{d}_f{f:02}_{m}"
                try:
                    data = check(objective, m, args.seeds, args.budget, args.traces, args.pom_device)
                    ok = all(row["passed"] for row in data)
                    (args.out/(name+".json")).write_text(json.dumps(data, allow_nan=False)+"\n")
                    print(name, ok, [round(max(row[k] for row in data),12) for k in
                                    ("max_replay_error_ratio","max_coordinate_error","endpoint_error_ratio")], flush=True)
                    failed += int(not ok)
                except Exception:
                    traceback.print_exc()
                    failed += 1
            del objective
    if failed:
        raise SystemExit(f"{failed} failed method/function cases")


if __name__ == "__main__":
    main()
