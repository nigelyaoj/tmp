"""Run frozen baselines on one GPU, reusing each BBOB instance across methods."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import METHODS, REPO, ROOT
from .policies import checkpoint
from .search import build_problem, search


def save(path: Path, data: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def table(path: Path, rows: list[dict]) -> None:
    with path.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def sources() -> dict[str, str]:
    hashes = {}
    for pkg in (ROOT/"baseline_gpu", ROOT/"vendor", ROOT/"original", REPO/"gpu_large",
                REPO/"gpu_incremental_ordered"):
        for file in sorted(pkg.rglob("*")):
            if file.suffix in {".py", ".cpp", ".json", ".toml"} and not file.name.startswith("._"):
                hashes[file.relative_to(REPO).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--dimensions", type=int, nargs="+", required=True)
    parser.add_argument("--functions", type=int, nargs="+", default=list(range(1,25)))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1,21)))
    parser.add_argument("--budget", type=int, help="FE per repeat, defaults to 100*D")
    parser.add_argument("--group-budget", type=int, default=400)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pom-device", choices=["cuda:0","cpu"], default="cuda:0")
    parser.add_argument("--evotf-device", choices=["cpu","cuda:0"], default="cpu",
                        help="CPU matches the original protocol. CUDA requires a separately verified JAX GPU build.")
    parser.add_argument("--full-rotation", action="store_true")
    args = parser.parse_args()
    for field in ("methods", "dimensions", "functions", "seeds"):
        values = getattr(args, field)
        if len(values) != len(set(values)):
            parser.error(f"Duplicate {field}")
    if (min(args.seeds) < 0 or not 1 <= len(args.seeds) <= 20 or args.group_budget <= 0
            or (args.budget is not None and args.budget <= 0)
            or any(not 1 <= f <= 24 for f in args.functions)
            or any(not 100 <= d <= 10000 or d % 100 for d in args.dimensions)):
        parser.error("Require 1..20 nonnegative seeds, positive budgets, F1..24 and D100..10000 in steps of 100")
    if args.evotf_device == "cuda:0":
        os.environ["JAX_PLATFORMS"] = "cuda,cpu"
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    plan = dict(methods=args.methods, dimensions=args.dimensions, functions=args.functions,
                seeds=args.seeds, budget=args.budget, group_size=100, group_budget=args.group_budget,
                instance=1, suite="bbob", pom_device=args.pom_device, evotf_device=args.evotf_device,
                full_rotation=args.full_rotation, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                models={m:hashlib.sha256(checkpoint(m).read_bytes()).hexdigest() for m in args.methods},
                source_sha256=sources())
    old = out/"config.json"
    if old.exists() and json.loads(old.read_text()) != plan:
        raise ValueError("Config or source changed. Use a fresh output directory.")
    save(old, plan)
    all_rows, summaries = [], []
    for dimension in args.dimensions:
        budget = 100*dimension if args.budget is None else args.budget
        for fid in args.functions:
            objective = None
            for method in args.methods:
                case = out / f"d{dimension}" / f"f{fid:02}" / method
                case.mkdir(parents=True, exist_ok=True)
                done = case/"summary.json"
                if not done.exists():
                    if objective is None:
                        before = time.perf_counter()
                        objective = build_problem(dimension, fid, out/"native_build")
                        torch.cuda.synchronize()
                        setup = time.perf_counter()-before
                    torch.cuda.reset_peak_memory_stats()
                    def report(tick: dict) -> None:
                        save(case/"progress.json", tick)
                        print(json.dumps(dict(method=method, dimension=dimension, function=fid,
                                              FE=tick["FE"], budget=budget)), flush=True)
                    result = search(objective, method, args.seeds, budget, group_budget=args.group_budget,
                                    pom_device=args.pom_device, evotf_device=args.evotf_device,
                                    incremental=not args.full_rotation, progress=report)
                    save(case/"per_run.json", result.rows)
                    save(case/"history.json", result.history)
                    np.save(case/"winners.npy", result.winners)
                    summary = dict(method=method, dimension=dimension, function=fid, instance=1,
                                   scoring=result.rows[0]["scoring"],
                                   repeats=len(args.seeds), budget=budget, physical_search_fe=sum(result.counts)*len(args.seeds),
                                   full_budget=budget==100*dimension, shared_problem_setup_seconds=setup,
                                   search_seconds=result.seconds, mean_regret=float(np.mean([r["final_regret"] for r in result.rows])),
                                   worst_full_rescore_ratio=max(r["error_over_tolerance"] for r in result.rows),
                                   peak_torch_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
                    save(done, summary)
                    print(json.dumps(summary), flush=True)
                rows = json.loads((case/"per_run.json").read_text())
                summary = json.loads(done.read_text())
                if ([r["seed"] for r in rows] != args.seeds or not (case/"winners.npy").exists()
                        or any((r["FE"],r["function"],r["dimension"],r["method"]) != (budget,fid,dimension,method)
                               for r in rows) or summary["physical_search_fe"] != budget*len(args.seeds)):
                    raise ValueError(f"Incomplete saved result at {case}")
                all_rows.extend(rows)
                summaries.append(summary)
                table(out/"per_function.csv", summaries)
                table(out/"per_run.csv", all_rows)
            del objective
    save(out/"summary.json", dict(complete=True, cases=len(summaries), runs=len(all_rows),
                                 physical_search_fe=sum(r["FE"] for r in all_rows)))


if __name__ == "__main__":
    main()
