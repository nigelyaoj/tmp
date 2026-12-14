"""Run the original random-group protocol with one GPU BBOB objective per problem."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import time
from typing import Callable

import numpy as np
import torch

from . import METHODS
from .policies import propose
from .precise import native_problem, native_proposals, needs_native
from original.grouping import random_groups
from gpu_incremental_ordered.objective import prepare_rotation
from gpu_large.objective import build_objective


@dataclass(frozen=True)
class Group:
    indices: np.ndarray
    seeds: list[int]
    budget: int


@dataclass
class Audit:
    initial: np.ndarray | None = None
    groups: list[Group] = field(default_factory=list)
    proposals: list[np.ndarray] = field(default_factory=list)
    scores: list[np.ndarray] = field(default_factory=list)


@dataclass
class Result:
    rows: list[dict]
    winners: np.ndarray
    seconds: float
    counts: list[int]
    history: list[dict]


class PartialBatch(Exception):
    """The genuine prefix was charged. There is no complete population to return."""


def build_problem(dimension: int, function: int, work: Path):
    if dimension % 100 or not 100 <= dimension <= 10000 or not 1 <= function <= 24:
        raise ValueError("Expected BBOB F1..F24 and D100..D10000 in multiples of 100")
    return build_objective(function, dimension, torch.device("cuda:0"), work, lambda _: None)


def plan(dimension: int, seeds: list[int], budget: int, group_budget: int):
    streams = [np.random.SeedSequence(s).spawn(3) for s in seeds]
    initial = np.stack([np.random.default_rng(a).uniform(
        np.full(dimension, -5.), np.full(dimension, 5.), (min(100,budget), dimension))
        for a, _, _ in streams])
    partitions = [np.random.default_rng(p) for _, p, _ in streams]
    optimizers = [np.random.default_rng(o) for _, _, o in streams]
    groups = []
    remaining = budget - initial.shape[1]
    while remaining:
        cycle = [random_groups(dimension, 100, rng) for rng in partitions]
        for indices in zip(*cycle):
            cost = min(remaining, group_budget)
            groups.append(Group(np.stack(indices), [int(g.integers(2**32)) for g in optimizers], cost))
            remaining -= cost
            if not remaining:
                break
    return initial, groups


class Scorer:
    """The context stays fixed for a whole visit, even when a better point is found."""
    def __init__(self, objective, incremental: bool, native: bool = False):
        self.objective = objective
        self.incremental = incremental and not native
        self.native = native_problem(objective.function, objective.dimension) if native else None
        if self.native is not None:
            self.native.reset()
            if self.native.optimum.y != objective.optimum:
                raise ValueError("Original IOH and GPU optimum metadata differ")
        self.device = objective.xopt.device
        self.dimension = objective.dimension
        self.physical = 0
        self.valid = torch.ones((), device=self.device, dtype=torch.bool)

    def evaluate(self, full: torch.Tensor, rotated: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = full.shape
        if d != self.dimension or n == 0:
            raise ValueError("Empty batch or invalid BBOB dimension")
        if self.native is None:
            values = self.objective.score(full.reshape(b*n,d), rotated).reshape(b,n)
        else:
            before = self.native.state.evaluations
            raw = self.native(full.reshape(b*n,d).cpu().numpy())
            if self.native.state.evaluations - before != b*n:
                raise ValueError("IOH evaluation count mismatch")
            values = torch.as_tensor(np.asarray(raw), device=self.device).reshape(b,n)
        self.physical += b*n
        self.valid.logical_and_(torch.isfinite(values).all())
        return values

    def begin(self, context: torch.Tensor, group: np.ndarray) -> None:
        self.context = context
        self.indices = torch.as_tensor(group, device=self.device)
        self.rotation = (prepare_rotation(self.objective.score, context, self.indices)
                         if self.incremental else None)

    def candidates(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device, dtype=torch.float64)
        b, n, _ = x.shape
        self.valid.logical_and_((x.abs() <= 5).all())
        full = self.context[:, None, :].expand(-1, n, -1).clone()
        full.scatter_(2, self.indices[:, None, :].expand_as(x), x)
        state = self.rotation
        rotated = None
        if state is not None:
            delta = x * state.affine_scale + state.affine_shift - state.context_group
            # LDE asks for 200 points, and a tail can have any positive length.
            rotated = (torch.bmm(delta, state.matrix_rows) + state.rotated_context[:, None, :]).reshape(b*n,-1)
        return self.evaluate(full, rotated)


@torch.no_grad()
def search(objective, method: str, seeds: list[int], budget: int, *, group_budget: int = 400,
           pom_device: str = "cuda:0", evotf_device: str = "cpu", incremental: bool = True,
           audit: Audit | None = None, progress: Callable[[dict], None] | None = None) -> Result:
    if method not in METHODS or budget <= 0 or group_budget <= 0 or not seeds or min(seeds) < 0:
        raise ValueError("Expected a supported method, positive budgets and nonnegative seeds")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeat seeds must be distinct")
    torch.set_default_dtype(torch.float64)
    device = objective.xopt.device
    b = len(seeds)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    initial, groups = plan(objective.dimension, seeds, budget, group_budget)
    native = needs_native(method, objective.function)
    scorer = Scorer(objective, incremental, native)
    x = torch.as_tensor(initial, device=device)
    y = scorer.evaluate(x)
    ids = torch.arange(b, device=device)
    best, idx = y.min(1)
    context = x[ids, idx].clone()
    best_fe = idx + 1
    used = initial.shape[1]
    counts = [used]
    history = []
    if audit is not None:
        audit.initial = initial
        audit.groups = groups
        audit.scores.append(y.cpu().numpy())
    for visit, group in enumerate(groups):
        scorer.begin(context, group.indices)
        trial_best = best
        trial_x = context.gather(1, scorer.indices)
        remaining = group.budget

        def score(rows: torch.Tensor) -> torch.Tensor:
            nonlocal trial_best, trial_x, best_fe, used, remaining
            if rows.ndim != 3 or rows.shape[0] != b or rows.shape[-1] != 100 or not remaining:
                raise ValueError(f"Unexpected {method} population or exhausted group")
            n = min(remaining, rows.shape[1])
            active = rows[:, :n].to(device, dtype=torch.float64)
            values = scorer.candidates(active)
            batch_best, index = values.min(1)
            improved = batch_best < trial_best
            trial_x = torch.where(improved[:, None], active[ids,index], trial_x)
            best_fe = torch.where(improved, used + index + 1, best_fe)
            trial_best = torch.minimum(trial_best, batch_best)
            if audit is not None:
                audit.proposals.append(active.cpu().numpy())
                audit.scores.append(values.cpu().numpy())
            counts.append(n)
            remaining -= n
            used += n
            if n < rows.shape[1]:
                raise PartialBatch
            return values.to(rows.device)

        try:
            if native:
                native_proposals(method, group.seeds, group.budget, score)
            else:
                propose(method, group.seeds, group.budget, score, pom_device, evotf_device)
        except PartialBatch:
            if remaining:
                raise
        if remaining:
            raise RuntimeError(f"{method} left {remaining} uncharged evaluations")
        context.scatter_(1, scorer.indices, trial_x)
        best = trial_best
        if (visit+1) % 25 == 0 or visit+1 == len(groups):
            tick = dict(visit=visit+1, visits=len(groups), FE=used, best_raw=best.cpu().tolist(),
                        elapsed_seconds=time.perf_counter()-start)
            history.append(tick)
            if progress is not None:
                progress(tick)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if not bool(scorer.valid) or used != budget or scorer.physical != budget*b:
        raise ValueError(f"Bad search data or FE ledger: {used}, {scorer.physical}")
    # This separate full transform is outside the search FE ledger.
    verified = objective.score(context)
    ratio = (verified-best).abs() / (1e-10 + 1e-10 * (verified-objective.optimum).abs())
    if not bool(torch.isfinite(ratio).all()) or float(ratio.max()) > 1:
        raise FloatingPointError(f"Final full transform failed: {float(ratio.max())}")
    rows = [dict(method=method, function=objective.function, dimension=objective.dimension,
                 scoring="ioh_cpu" if native else "cuda_fp64",
                 instance=1, seed=seed, FE=used, best_raw=float(best[i]), best_fe=int(best_fe[i]),
                 optimum=float(objective.optimum), final_regret=max(0.,float(best[i])-objective.optimum),
                 full_transform_raw=float(verified[i]), error_over_tolerance=float(ratio[i]),
                 groups_processed=len(groups), cycles_started=(len(groups)+objective.dimension//100-1)//(objective.dimension//100),
                 initial_sha256=hashlib.sha256(initial[i].tobytes()).hexdigest())
            for i, seed in enumerate(seeds)]
    return Result(rows, context.cpu().numpy(), elapsed, counts, history)
