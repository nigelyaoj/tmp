"""Qualify contextual rotation reuse against full GPU and archived native scoring."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from ofm_benchmark.highdim_backends import objective as native_objective
from .objective import build_objective


def probes(dimension: int, xopt: np.ndarray, mode: str, seed: int):
    rng = np.random.default_rng(seed)
    groups = np.stack([np.sort(rng.choice(dimension, 100, replace=False)) for _ in range(20)])
    if mode == "near_optimum":
        context = np.clip(xopt + rng.normal(0., 1e-7, (20, dimension)), -5., 5.)
        values = np.clip(xopt[groups][:, None, :] + rng.normal(0., 1e-7, (20, 100, 100)), -5., 5.)
    else:
        context = (rng.choice([-5., 5.], (20, dimension)) if mode == "boundary"
                   else rng.uniform(-5., 5., (20, dimension)))
        values = rng.uniform(-5., 5., (20, 100, 100))
    values[:, 0] = np.take_along_axis(context, groups, axis=1)
    values[:, 50:60] = values[:, :10]
    points = np.broadcast_to(context[:, None], (20, 100, dimension)).copy()
    np.put_along_axis(points, groups[:, None, :], values, axis=2)
    return context, groups, points


def median_gpu_ms(action, repeats: int = 5) -> float:
    action()
    torch.cuda.synchronize()
    elapsed = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        action()
        end.record()
        end.synchronize()
        elapsed.append(start.elapsed_time(end))
    return statistics.median(elapsed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[500, 1000])
    parser.add_argument("--functions", type=int, nargs="+", default=list(range(1, 25)))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    records = []
    for dimension in args.dimensions:
        for function in args.functions:
            objective = build_objective(args.assets, function, dimension, device)
            with native_objective(args.assets, "bbob", function, 1, dimension, device) as (native, _):
                for mode in ("uniform", "boundary", "near_optimum"):
                    context, group, points = probes(dimension, native.xopt, mode,
                                                    20261210 + 100 * dimension + function)
                    expected = native.eval_many(points.reshape(-1, dimension)).reshape(20, 100)
                    context_gpu = torch.as_tensor(context, device=device)
                    group_gpu = torch.as_tensor(group, device=device)
                    flat = torch.as_tensor(points.reshape(-1, dimension), device=device)
                    objective.clear_group()
                    full = objective(flat).cpu().numpy().reshape(20, 100)
                    objective.prepare_group(context_gpu, group_gpu)
                    incremental = objective(flat).cpu().numpy().reshape(20, 100)
                    tolerance = 1e-10 + 1e-10 * np.abs(expected - native.optimum)
                    ratio = float(np.max(np.abs(incremental - expected) / tolerance))
                    full_ratio = float(np.max(np.abs(incremental - full) / tolerance))
                    duplicate_exact = bool(np.array_equal(incremental[:, :10], incremental[:, 50:60]))
                    order_exact = bool(np.array_equal(np.argsort(expected, axis=1, kind="stable"),
                                                      np.argsort(incremental, axis=1, kind="stable")))
                    # Near-optimum values can be indistinguishable at the certified tolerance.
                    passed = bool(np.isfinite(incremental).all() and ratio <= 1 and full_ratio <= 1
                                  and duplicate_exact and (mode == "near_optimum" or order_exact))
                    record = dict(dimension=dimension, function=function, mode=mode, points=2000,
                                  native_max_error_over_tolerance=ratio,
                                  full_gpu_max_error_over_tolerance=full_ratio,
                                  identical_points_exact=duplicate_exact, native_order_exact=order_exact,
                                  passed=passed)
                    if function == 10 and mode == "uniform":
                        def full_visit():
                            objective.clear_group()
                            objective(flat)
                            objective(flat)
                        def incremental_visit():
                            objective.prepare_group(context_gpu, group_gpu)
                            objective(flat)
                            objective(flat)
                        full_ms = median_gpu_ms(full_visit)
                        incremental_ms = median_gpu_ms(incremental_visit)
                        record.update(full_visit_ms=full_ms, incremental_visit_ms=incremental_ms,
                                      objective_visit_speedup=full_ms / incremental_ms)
                    records.append(record)
                    (args.out / f"d{dimension}_f{function:02}_{mode}.json").write_text(json.dumps(record, indent=2))
                    print(json.dumps(record), flush=True)
            del objective
            gc.collect()
            torch.cuda.empty_cache()
    (args.out / "summary.json").write_text(json.dumps(records, indent=2))
    if not all(record["passed"] for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
