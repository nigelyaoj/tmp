"""Time one full BBOB problem, with reproducible seeds and resumable artifacts."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from causal_population.inference import load_policy
from ofm_benchmark import highdim, highdim_reference
from ofm_benchmark.catalog import cases, load
from ofm_benchmark.highdim_backends import objective
from ofm_benchmark.runner import validate, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--function", type=int, default=10)
    parser.add_argument("--dimension", type=int, choices=(500, 1000, 3000, 5000), default=1000)
    parser.add_argument("--skip-audit", action="store_true", help="Reuse an already successful paired audit")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--lanes", type=int, default=20)
    parser.add_argument("--modes", nargs="+", choices=("reference", "optimized"),
                        default=["reference", "optimized"])
    args = parser.parse_args()
    if not 1 <= args.lanes <= args.repeats <= 20 or not 1 <= args.function <= 24:
        parser.error("Expected 1 <= lanes <= repeats <= 20 and a BBOB function 1..24")
    args.out.mkdir(parents=True, exist_ok=True)
    group = next(g[:args.repeats] for g in cases(load(), "highdim")
                 if (g[0]["suite"], g[0]["function"], g[0]["dimension"]) == ("bbob", args.function, args.dimension))
    config = dict(checkpoint=str(args.checkpoint.resolve()), assets=str(args.assets.resolve()),
                  function=args.function, dimension=args.dimension, repeats=args.repeats, lanes=args.lanes,
                  instance=1, budget=100*args.dimension, cases=group, modes=args.modes,
                  source_sha256={m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                                 for m in (highdim, highdim_reference)})
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output directory belongs to a different experiment")
    write_json(config_path, config)
    torch.set_num_threads(1)
    started = time.perf_counter()
    model, model_config = load_policy(args.checkpoint, device="cuda:0")
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-started
    print(json.dumps(dict(event="loaded", seconds=load_seconds,
                          amp=model_config.train.amp_dtype, gpu=torch.cuda.get_device_name())), flush=True)

    # Same model batch shape for the paired execution comparison. Check every
    # evaluated full point/score on short trajectories, including repartitioning.
    audits = []
    for fid in (() if args.skip_audit else (1, 10, 15, 21)):
        short = next(g[:2] for g in cases(load(), "highdim")
                     if (g[0]["suite"], g[0]["function"], g[0]["dimension"]) == ("bbob", fid, 1000))
        short = [{**c, "budget": 2400} for c in short]
        with objective(args.assets, "bbob", fid, 1, 1000, torch.device("cuda:0")) as (problem, backend):
            original_eval = problem.eval_many
            signatures = []
            outputs = []
            for module in (highdim_reference, highdim):
                x_digest, y_digest = hashlib.sha256(), hashlib.sha256()
                def score(points: np.ndarray) -> np.ndarray:
                    values = original_eval(points)
                    x_digest.update(np.ascontiguousarray(points).tobytes())
                    y_digest.update(np.ascontiguousarray(values).tobytes())
                    return values
                problem.eval_many = score
                with ExitStack() as stack:
                    if module is highdim:
                        stack.enter_context(torch.inference_mode())
                        stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
                    outputs.append(module.run_cases(short, [problem]*2,
                                                   lambda requests: module.predict(model, requests)))
                signatures.append((x_digest.hexdigest(), y_digest.hexdigest()))
            problem.eval_many = original_eval
            if signatures[0] != signatures[1] or outputs[0] != outputs[1]:
                raise AssertionError(f"Optimized trajectory differs on F{fid}")
            audits.append(dict(function=fid, backend=backend, point_sha256=signatures[0][0],
                               fitness_sha256=signatures[0][1], exact=True))
            print(json.dumps(dict(event="audit_pass", function=fid)), flush=True)
    write_json(args.out / "audit.json", audits)

    measurements = []
    for mode in args.modes:
        path = args.out / f"{mode}.json"
        if path.exists():
            measurements.append(json.loads(path.read_text()))
            continue
        module = highdim if mode == "optimized" else highdim_reference
        original_predict = module.predict
        calls, prediction_seconds = 0, 0.0
        started = time.perf_counter()
        def timed_predict(policy, requests):
            nonlocal calls, prediction_seconds
            before = time.perf_counter()
            children = original_predict(policy, requests)
            prediction_seconds += time.perf_counter()-before
            calls += 1
            if calls % 50 == 0:
                print(json.dumps(dict(event="progress", mode=mode, calls=calls,
                                      elapsed_seconds=time.perf_counter()-started)), flush=True)
            return children
        module.predict = timed_predict
        rows = []
        torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            for offset in range(0, len(group), args.lanes):
                rows.extend(module.evaluate(model, group[offset:offset+args.lanes], assets=args.assets, cpus=1))
        finally:
            module.predict = original_predict
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-started
        for case, row in zip(group, rows):
            validate(case, row)
        record = dict(mode=mode, seconds=elapsed, prediction_seconds=prediction_seconds,
                      other_seconds=elapsed-prediction_seconds, batched_model_calls=calls,
                      peak_memory_bytes=torch.cuda.max_memory_allocated(),
                      rows=[{**case, **row} for case, row in zip(group, rows)])
        write_json(path, record)
        measurements.append(record)
        print(json.dumps({k: v for k, v in record.items() if k != "rows"}), flush=True)
    exact = len(measurements) == 2 and measurements[0]["rows"] == measurements[1]["rows"]
    if len(measurements) == 2 and not exact:
        raise AssertionError("Full-budget endpoints differ at fixed batch shape")
    best = min(measurements, key=lambda x: x["seconds"])
    summary = dict(load_seconds=load_seconds, function=args.function, dimension=args.dimension, repeats=args.repeats,
                   lanes=args.lanes, full_budget_rows_exact=exact,
                   timings={r["mode"]: r["seconds"] for r in measurements},
                   three_similar_problems_seconds=3*best["seconds"],
                   note="Three-problem value is an estimate for similar function cost, excluding model loading.")
    if len(measurements) == 2:
        summary["speedup"] = measurements[0]["seconds"]/measurements[1]["seconds"]
    write_json(args.out / "summary.json", summary)
    with (args.out / "per_run.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(best["rows"][0]))
        writer.writeheader()
        writer.writerows(best["rows"])
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
