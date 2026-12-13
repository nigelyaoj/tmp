"""Dimension-independent GPU BBOB initialization and contextual scoring."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch

from gpu_incremental_ordered.objective import GPUObjective
from .bbob_formulas import build_score
from .instances import RotationFactory, optimum


def build_objective(function: int, dimension: int, device: torch.device, build_dir: Path,
                    progress: Callable[[dict], None]) -> GPUObjective:
    rotations: dict[int, torch.Tensor] = {}
    factory = RotationFactory(device, build_dir, progress)

    def rotation(d: int, seed: int) -> torch.Tensor:
        if seed not in rotations:
            rotations[seed] = factory(d, seed)
        return rotations[seed]

    seed = (function - 1 if function in (4, 18) else function) + 10000
    second = rotation(dimension, seed) if function in (9, 19) else None
    xopt, fopt = optimum(function, dimension, build_dir, second)

    def product(left, right):
        with torch.autocast("cuda", enabled=False):
            return (torch.as_tensor(left, device=device, dtype=torch.float64)
                    @ torch.as_tensor(right, device=device, dtype=torch.float64))

    scorer = build_score(function, dimension, 1, device, optimum=fopt, xopt=xopt,
                         load_rotation=rotation, ordered_product=product)
    objective = GPUObjective(function, dimension, fopt, torch.as_tensor(xopt, device=device),
                             scorer, dict(backend="bbob2009_full_dense_mgs_fp64_cuda",
                                          rotation="full Gaussian; coordinate-ordered FP64 modified Gram-Schmidt",
                                          archived_bitwise_compatibility=False))
    # Initialization sources are no longer needed after the scoring closure
    # owns its final matrices. No D-by-D file is written to shared storage.
    rotations.clear()
    del second
    return objective


def qualify_context_rotation(objective: GPUObjective, *, repeats: int = 20) -> dict:
    """Compare full and incremental scoring on every repeat, including ties."""
    d, device = objective.dimension, objective.xopt.device
    rng = np.random.default_rng(20261211 + d * 100 + objective.function)
    context = torch.as_tensor(rng.uniform(-5., 5., (repeats, d)), device=device)
    groups = torch.as_tensor(np.stack([np.sort(rng.choice(d, 100, replace=False))
                                       for _ in range(repeats)]), device=device)
    values = torch.as_tensor(rng.uniform(-5., 5., (repeats, 100, 100)), device=device)
    values[:, 50:60] = values[:, :10]
    points = context[:, None].expand(-1, 100, -1).clone()
    points.scatter_(2, groups[:, None].expand(-1, 100, -1), values)
    objective.clear_group()
    full = objective(points.reshape(-1, d)).reshape(repeats, 100)
    objective.prepare_group(context, groups)
    incremental = objective(points.reshape(-1, d)).reshape_as(full)
    tolerance = 1e-10 + 1e-10 * (full - objective.optimum).abs()
    ratio = float(((full - incremental).abs() / tolerance).max())
    duplicates = bool(torch.equal(incremental[:, :10], incremental[:, 50:60]))
    rank_equal = bool(torch.equal(torch.argsort(full, stable=True), torch.argsort(incremental, stable=True)))
    finite = bool(torch.isfinite(full).all() & torch.isfinite(incremental).all())
    objective.clear_group()
    record = dict(points=repeats * 100, max_error_over_tolerance=ratio,
                  identical_points_exact=duplicates, ranks_equal=rank_equal, finite=finite)
    if not finite or ratio > 1 or not duplicates or not rank_equal:
        raise FloatingPointError(f"Full/incremental BBOB scoring disagree: {record}")
    objective.qualification["context_rotation"] = record
    return record
