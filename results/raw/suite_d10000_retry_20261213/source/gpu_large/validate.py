"""Check the new instance initializer against archived native BBOB instances."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from ofm_benchmark.highdim_backends import objective as native_objective
from ofm_benchmark.runner import write_json
from .bbob_formulas import _uniform
from .instances import normal_values
from .objective import build_objective


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[500,1000])
    parser.add_argument("--functions", type=int, nargs="+", default=list(range(1,25)))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    u = _uniform(20000, 10001)
    expected = np.array([math.sqrt(-2*math.log(a))*math.cos(2*math.pi*b) or 1e-99
                         for a,b in zip(u[:10000],u[10000:])])
    actual = normal_values(10000, 10001, args.out / "native_build")
    if not np.array_equal(actual, expected):
        raise AssertionError(f"Native Gaussian stream mismatch: {np.max(np.abs(actual-expected))}")
    records = []
    for dimension in args.dimensions:
        for function in args.functions:
            started = time.perf_counter()
            objective = build_objective(function, dimension, device, args.out / "native_build",
                                        lambda record: None)
            with native_objective(args.assets,"bbob",function,1,dimension,device) as (native, backend):
                rng = np.random.default_rng(20261211+dimension*100+function)
                points = rng.uniform(-5.,5.,(128,dimension))
                points[:4] = np.array([np.zeros(dimension),np.full(dimension,-5.),np.full(dimension,5.),native.xopt])
                points[4:12] = np.clip(native.xopt+rng.normal(0.,1e-7,(8,dimension)),-5.,5.)
                points[80:90] = points[20:30]
                reference = native.eval_many(points)
                values = objective(torch.as_tensor(points,device=device)).cpu().numpy()
                tolerance = 1e-10+1e-10*np.abs(reference-native.optimum)
                ratio = float(np.max(np.abs(values-reference)/tolerance))
                xopt_error = float(np.max(np.abs(objective.xopt.cpu().numpy()-native.xopt)))
                exact_duplicate = bool(np.array_equal(values[80:90],values[20:30]))
                record = dict(function=function,dimension=dimension,points=len(points),
                              max_error_over_tolerance=ratio, xopt_max_error=xopt_error,
                              fopt_equal=objective.optimum==native.optimum,
                              identical_points_exact=exact_duplicate, seconds=time.perf_counter()-started,
                              passed=bool(np.isfinite(values).all() and ratio<=1 and exact_duplicate
                                          and xopt_error<=1e-9 and objective.optimum==native.optimum))
                records.append(record)
                write_json(args.out/f"d{dimension}_f{function:02}.json",record)
                print(json.dumps(record),flush=True)
            del objective
            gc.collect()
            torch.cuda.empty_cache()
    write_json(args.out/"summary.json",dict(gaussian_stream_bitwise_exact=True,checks=records,
                                          passed=all(record["passed"] for record in records)))
    if not all(record["passed"] for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
