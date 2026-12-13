"""Run a fixed list of large-dimensional BBOB cases with one resident OFM model."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from causal_population.inference import load_policy
from ofm_benchmark.runner import validate, write_json
from .objective import build_objective, qualify_context_rotation
from .search import GPUPolicy, prepare_random_plan, run_search


def make_cases(function: int, dimension: int, repeats: int, budget: int) -> list[dict]:
    result = []
    for repeat in range(repeats):
        material = f"metabbo-highdim-20261108-seeds-v1/bbob/{function}/{dimension}/{repeat}".encode()
        result.append(dict(stage="highdim", suite="bbob", function=function, dimension=dimension,
                           instance=1, problem_id=f"bbob_F{function}_I1", repeat=repeat, budget=budget,
                           seed=int.from_bytes(hashlib.sha256(material).digest()[:4], "big")))
    return result


def run_problem(args: argparse.Namespace, function: int, model, model_config) -> dict:
    out = args.out / "problems" / f"f{function:02}"
    out.mkdir(parents=True, exist_ok=True)
    cases = make_cases(function, args.dimension, args.repeats, args.budget)
    config = dict(cases=cases, checkpoint=str(args.checkpoint), policy_batch=args.repeats,
                  precision=model_config.train.amp_dtype, instance=1,
                  backend="bbob2009_full_dense_mgs_fp64_cuda",
                  budget_kind="full_100D" if args.budget==100*args.dimension else "explicit_short_budget",
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(Path(__file__).parent.glob('*')) if p.suffix in ('.py','.cpp')})
    if (out / "config.json").exists():
        if json.loads((out / "config.json").read_text()) != config:
            raise ValueError("Existing problem configuration differs; use a new output directory")
        if (out / "summary.json").exists():
            return json.loads((out / "summary.json").read_text())
    write_json(out / "config.json", config)
    device = next(model.parameters()).device
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    def progress(record: dict) -> None:
        print(json.dumps(dict(function=function, **record)), flush=True)

    objective = build_objective(function, args.dimension, device, args.out / "native_build", progress)
    torch.cuda.synchronize(device)
    initialization_seconds = time.perf_counter() - started
    qualification_started = time.perf_counter()
    qualify_context_rotation(objective, repeats=args.repeats)
    torch.cuda.synchronize(device)
    qualification_seconds = time.perf_counter() - qualification_started
    setup_started = time.perf_counter()
    plan = prepare_random_plan(cases, device)
    policy = GPUPolicy(model, len(cases))
    torch.cuda.synchronize(device)
    random_plan_seconds = time.perf_counter() - setup_started
    progress(dict(event="prepared", initialization_seconds=initialization_seconds,
                  qualification_seconds=qualification_seconds, random_plan_seconds=random_plan_seconds,
                  allocated_gib=torch.cuda.memory_allocated(device)/2**30))
    history = []

    def search_progress(record: dict) -> None:
        history.append(record)
        write_json(out / "history.json", history)
        progress(dict(event="search", **record))

    result = run_search(cases, plan, objective, policy, amp_dtype=model_config.train.amp_dtype,
                        progress=search_progress)
    # Re-score final incumbents using the full dense transform, independent of
    # the cached active-group path used by search. This is outside the FE ledger.
    objective.clear_group()
    check = objective(torch.as_tensor(result.winners, device=device)).cpu().numpy()
    best = np.array([row["best_raw"] for row in result.rows])
    tolerance = 1e-10 + 1e-10 * np.abs(check - objective.optimum)
    ratio = float(np.max(np.abs(best - check) / tolerance))
    if not np.isfinite(check).all() or ratio > 1:
        raise FloatingPointError(f"Final incumbents fail full-transform verification: {ratio}")
    rows = []
    for case, row, checked in zip(cases, result.rows, check):
        validate(case, row)
        rows.append({**case, **row, "objective_backend":"bbob2009_full_dense_mgs_fp64_cuda",
                     "full_transform_raw":float(checked),
                     "final_regret":max(0., row["best_raw"]-objective.optimum)})
    write_json(out / "per_run.json", rows)
    np.save(out / "winners.npy", result.winners)
    with (out / "per_run.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(function=function, dimension=args.dimension, repeats=len(rows), instance=1,
                   budget_per_repeat=args.budget, physical_search_evaluations=args.budget*len(rows),
                   initialization_seconds=initialization_seconds, qualification_seconds=qualification_seconds,
                   random_plan_seconds=random_plan_seconds, search_seconds=result.elapsed_seconds,
                   setup_plus_search_seconds=initialization_seconds+random_plan_seconds+result.elapsed_seconds,
                   problem_wall_seconds=time.perf_counter()-started,
                   stage_seconds=result.stage_seconds,
                   peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30,
                   final_check_max_error_over_tolerance=ratio, qualification=objective.qualification,
                   mean_regret=float(np.mean([row["final_regret"] for row in rows])))
    write_json(out / "summary.json", summary)
    progress(dict(event="completed", **{k:v for k,v in summary.items() if k != "function"}))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dimension", type=int, default=10000)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--budget", type=int, help="Defaults to the original 100*D budget")
    parser.add_argument("--functions", type=int, nargs="+", default=list(range(1,25)))
    parser.add_argument("--worker-label", default="single")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 20 or any(not 1 <= f <= 24 for f in args.functions):
        parser.error("Expected 1..20 repeats and BBOB F1..F24")
    if args.dimension < 100 or args.dimension > 10000 or args.dimension % 100:
        parser.error("This validated in-memory runner supports multiples of 100 up to D10000")
    if args.budget is None:
        args.budget = 100*args.dimension
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    started = time.perf_counter()
    model, config = load_policy(args.checkpoint, device="cuda:0")
    torch.cuda.synchronize()
    startup = dict(event="loaded", worker=args.worker_label, load_seconds=time.perf_counter()-started,
                   gpu=torch.cuda.get_device_name(), amp=config.train.amp_dtype, functions=args.functions)
    write_json(args.out / f"{args.worker_label}_startup.json", startup)
    print(json.dumps(startup), flush=True)
    records = []
    for function in args.functions:
        try:
            result = run_problem(args, function, model, config)
            records.append(dict(status="completed", **result))
        except Exception:
            error = traceback.format_exc()
            print(error, flush=True)
            record = dict(function=function, status="failed", error=error)
            write_json(args.out / "problems" / f"f{function:02}" / "error.json", record)
            records.append(record)
        gc.collect()
        torch.cuda.empty_cache()
        write_json(args.out / f"{args.worker_label}_results.json", records)
    if any(record["status"] != "completed" for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
