"""Run a frozen bmi-5 baseline inside random-group cooperative coevolution."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np


DEFAULT_ARCHIVE = Path("/home/yichenli/scaling/code/metabbo_experiments_20261126")
INITIAL_POPULATION = 100


def random_groups(dimension, max_group_size, rng):
    group_count = (dimension + max_group_size - 1) // max_group_size
    groups = [np.sort(group) for group in np.array_split(rng.permutation(dimension), group_count)]
    return sorted(groups, key=lambda group: group[0])


class GroupBudgetReached(Exception):
    """A native batch requested more evaluations than the group had left."""


class GroupProblem:
    def __init__(self, objective, group, incumbent, incumbent_value, budget):
        self.objective = objective
        self.group = group
        self.context = incumbent
        self.best_point = incumbent
        self.best_value = incumbent_value
        self.dim = len(group)
        self.lb = objective.lower_bounds[group]
        self.ub = objective.upper_bounds[group]
        self.name = f"{objective.name}-group-{group[0]}"
        self.remaining = budget

    def eval(self, rows):
        if not len(rows):
            raise ValueError("The optimizer requested an empty evaluation batch")
        count = min(len(rows), self.remaining)
        if count:
            full_points = np.repeat(self.context[None, :], count, axis=0)
            full_points[:, self.group] = rows[:count]
            values = self.objective.eval(full_points)
            self.remaining -= count
            best_index = int(np.argmin(values))
            if values[best_index] < self.best_value:
                self.best_point = full_points[best_index].copy()
                self.best_value = float(values[best_index])
        if count < len(rows):
            # Charge the prefix of the final batch without returning incomplete fitnesses.
            raise GroupBudgetReached
        return values


def run_grouped(method, objective, optimize, seed, max_group_size, group_budget):
    init_seed, partition_seed, optimizer_seed = np.random.SeedSequence(seed).spawn(3)
    init_rng = np.random.default_rng(init_seed)
    partition_rng = np.random.default_rng(partition_seed)
    optimizer_rng = np.random.default_rng(optimizer_seed)
    initial_points = init_rng.uniform(
        objective.lower_bounds,
        objective.upper_bounds,
        size=(min(INITIAL_POPULATION, objective.remaining), objective.dim),
    )
    values = objective.eval(initial_points)
    index = int(np.argmin(values))
    incumbent, incumbent_value = initial_points[index], float(values[index])

    cycles = groups_processed = 0
    while objective.remaining:
        groups = random_groups(objective.dim, max_group_size, partition_rng)
        for group in groups:
            budget = min(group_budget, objective.remaining)
            subproblem = GroupProblem(objective, group, incumbent, incumbent_value, budget)
            try:
                optimize(method, subproblem, int(optimizer_rng.integers(2**32)), budget)
            except GroupBudgetReached:
                if subproblem.remaining:
                    raise
            if subproblem.remaining:
                raise RuntimeError(f"{method} left {subproblem.remaining} group evaluations unused")
            incumbent, incumbent_value = subproblem.best_point, subproblem.best_value
            groups_processed += 1
            if not objective.remaining:
                break
        cycles += 1

    if incumbent_value != objective.best:
        raise RuntimeError("The cooperative incumbent disagrees with the full-objective ledger")
    return {"cycles_started": cycles, "groups_processed": groups_processed}


def load_runtime(archive, device):
    project = archive / "experiments/highdim_gpu"
    runtime = project / "production/bmi5/runtime"
    frozen = archive / "sources/workstation/highdim_20261108"
    legacy = runtime / "legacy"
    for path in (runtime / "deps", legacy / "src", frozen / "remaining/adapters.py"):
        if not path.exists():
            raise FileNotFoundError(f"Missing bmi-5 experiment dependency: {path}")
    os.environ["HD_LEGACY_ROOT"] = str(legacy)
    os.environ["HD_MODEL_DEVICE"] = device
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    sys.path[:0] = [str(legacy / "src"), str(runtime / "deps"), str(frozen)]
    from hdcore import Tracked, atomic_json, reference
    from remaining import run

    return Tracked, atomic_json, reference, run


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main(method, argv=None):
    parser = argparse.ArgumentParser(description=f"Run {method} with random variable grouping")
    parser.add_argument("--suite", choices=("bbob", "cec2013-lsgo"), default="bbob")
    parser.add_argument("--function", type=positive_int, required=True)
    parser.add_argument("--dimension", type=positive_int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--budget", type=positive_int, help="Total FEs, default 100 times the dimension")
    parser.add_argument("--group-size", type=positive_int, default=100, help="Maximum group dimension")
    parser.add_argument("--group-budget", type=positive_int, default=400, help="FEs per group visit")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this case")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    if method in {"rlepso", "gleet"}:
        parser.set_defaults(device="cpu")
    else:
        parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    max_function = 24 if args.suite == "bbob" else 15
    if args.function > max_function:
        parser.error(f"--function must be in 1..{max_function} for {args.suite}")

    budget = args.budget or 100 * args.dimension
    Tracked, atomic_json, reference, optimize = load_runtime(args.archive.resolve(), args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    case = {
        "method": method, "suite": args.suite, "function": args.function,
        "dimension": args.dimension, "instance": 1, "seed": args.seed,
        "budget": budget, "max_group_size": args.group_size, "group_budget": args.group_budget,
        "initial_fes": min(INITIAL_POPULATION, budget), "device": args.device,
    }
    atomic_json(args.output / "case.json", case)
    raw = reference(args.suite, args.function, args.dimension)
    try:
        objective = Tracked(raw, args.suite, args.function, args.dimension, budget, args.output)
        details = run_grouped(method, objective, optimize, args.seed, args.group_size, args.group_budget)
        report = objective.finish()
        if raw.evaluations != report["FE"]:
            raise RuntimeError("Benchmark evaluation count disagrees with the FE ledger")
        reference_optimum = None if args.suite == "cec2013-lsgo" and args.function == 14 else float(raw.optimum)
        atomic_json(args.output / "result.json", {
            **case, **report, **details, "fopt": reference_optimum, "status": "complete",
        })
    finally:
        raw.close()
    print(args.output / "result.json")
