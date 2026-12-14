"""Capture real original grouping + adapter trajectories for an independent comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from original import grouping

METHODS = {"pom": "pom_md_baseline", "metadistill_pom": "metadistill_pom",
           "lde": "lde_md_baseline", "evotf": "evotf", "gleet": "gleet", "rlepso": "rlepso"}


def record(method: str, fid: int, dimension: int, raw, runtime: tuple, seed: int,
           budget: int, out: Path) -> None:
    tracked, _, _, optimize = runtime
    target = out / f"d{dimension}_f{fid:02}_{method}_s{seed}_b{budget}.npz"
    if target.exists():
        return
    raw.raw.reset()
    with tempfile.TemporaryDirectory() as tmp:
        objective = tracked(raw, "bbob", fid, dimension, budget, Path(tmp), audit=True)
        groups, seeds, group_budgets, coordinates, scores, counts = [], [], [], [], [], []
        active = None
        original_eval = objective.eval
        def capture(rows):
            y = original_eval(rows)
            coordinates.append(rows[:, active].copy() if active is not None else rows.copy())
            scores.append(y.copy())
            counts.append(len(rows))
            return y
        def observe(name, subproblem, sub_seed, group_budget):
            nonlocal active
            active = subproblem.group.copy()
            groups.append(active)
            seeds.append(sub_seed)
            group_budgets.append(group_budget)
            return optimize(name, subproblem, sub_seed, group_budget)
        objective.eval = capture
        start = time.perf_counter()
        details = grouping.run_grouped(METHODS[method], objective, observe, seed, 100, 400)
        elapsed = time.perf_counter() - start
        result = objective.finish()
        objective.ledger._mmap.close()
        if raw.evaluations != budget or result["FE"] != budget:
            raise ValueError("Original IOH and Tracked budgets disagree")
        report = dict(method=method, dimension=dimension, function=fid, seed=seed, budget=budget,
                      seconds=elapsed, optimum=raw.optimum, best=result["best_raw"],
                      best_fe=result["best_fe"], candidate_hash=result["candidates_sha256"],
                      trace_hash=result["trace_sha256"], objective_seconds=result["objective_seconds"],
                      **details)
        temp = target.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.savez(stream, metadata=json.dumps(report), initial=coordinates[0],
                     active=np.vstack(coordinates[1:]), fitness=np.concatenate(scores),
                     groups=groups, seeds=seeds, group_budgets=group_budgets, counts=counts)
        temp.replace(target)
        print(json.dumps(report), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, default=grouping.DEFAULT_ARCHIVE)
    source.add_argument("--bundled", action="store_true", help="Use the packaged original adapters")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--functions", nargs="+", type=int, default=list(range(1,25)))
    parser.add_argument("--dimensions", nargs="+", type=int, default=[500,1000])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1,2])
    parser.add_argument("--budget", type=int, default=837)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    if args.budget <= 100:
        parser.error("Trajectory comparison requires at least one group visit (budget > 100)")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.bundled:
        from baseline_gpu.policies import checkpoint
        from hdcore import Tracked, atomic_json, reference
        from remaining import run
        for method in args.methods:
            checkpoint(method)
        runtime = (Tracked, atomic_json, reference, run)
    else:
        runtime = grouping.load_runtime(args.archive.resolve(), "cpu")
    for dim in args.dimensions:
        for fid in args.functions:
            raw = runtime[2]("bbob", fid, dim)
            try:
                for method in args.methods:
                    for seed in args.seeds:
                        record(method, fid, dim, raw, runtime, seed, args.budget, args.out)
            finally:
                raw.close()


if __name__ == "__main__":
    main()
