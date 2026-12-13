"""Reuse qualified archived instances, then score FP64 populations on GPU."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from ofm_benchmark.highdim_backends import objective as native_objective

from .bbob_formulas import build_score


@dataclass
class GPUObjective:
    function: int
    dimension: int
    optimum: float
    xopt: torch.Tensor
    score: Callable[[torch.Tensor], torch.Tensor]
    qualification: dict
    evaluations: int = 0

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        if points.ndim != 2 or points.shape[1] != self.dimension or not points.is_cuda:
            raise ValueError("Expected native-domain CUDA points [N,D]")
        result = self.score(points)
        self.evaluations += len(points)
        return result


def build_objective(assets: Path, function: int, dimension: int,
                    device: torch.device, *, probe_count: int = 100) -> GPUObjective:
    """Qualification is outside the optimization FE ledger and recorded explicitly."""
    with native_objective(assets,"bbob",function,1,dimension,device) as (reference, backend):
        rotations = Path(os.environ["SOEA_ROTATION_CACHE"]) / "reference-exact-mgs-e9f8fd520c4ab71a4"

        def rotation(d: int, seed: int) -> np.ndarray:
            path = rotations / f"{d}-{seed}.bin"
            # The native constructor has just checked the cache's FNV checksum
            # and its 100 archived point/value hashes before reaching this code.
            if not path.is_file() or path.stat().st_size != d*d*8+8:
                raise ValueError(f"Missing qualified rotation: {path}")
            return np.fromfile(path,dtype=np.float64,count=d*d).reshape(d,d)

        def product(left: np.ndarray, right: np.ndarray) -> np.ndarray:
            left, right = np.ascontiguousarray(left), np.ascontiguousarray(right)
            d = right.shape[0]
            if right.shape != (d,d) or left.ndim != 2 or left.shape[1] != d:
                raise ValueError("Invalid archived matrix product shape")
            if reference.gpu is None:
                raise ValueError("Exact matrix initialization requires the native GPU backend")
            out = np.empty_like(left)
            # A reserved non-address key cannot collide with native matrix keys.
            key = 1
            try:
                status = reference.gpu.multiply(key,right.ctypes.data,left.ctypes.data,
                                                None,out.ctypes.data,d,len(left))
                if status:
                    raise RuntimeError("Archived ordered matrix product failed")
            finally:
                reference.gpu.multiply(key,None,None,None,None,0,0)
            return out

        scorer = build_score(function,dimension,1,device,optimum=reference.optimum,
                             xopt=reference.xopt,load_rotation=rotation,ordered_product=product)
        rng = np.random.default_rng(20261210 + dimension * 100 + function)
        points = rng.uniform(-5,5,(max(8,probe_count),dimension))
        points[0], points[1], points[2], points[3] = 0.,-5.,5.,reference.xopt
        points[4] = np.clip(reference.xopt+1e-8,-5,5)
        points[5] = points[6]
        cpu = reference.eval_many(points)
        gpu = scorer(torch.as_tensor(points,device=device)).cpu().numpy()
        tolerance = 1e-10+1e-10*np.abs(cpu-reference.optimum)
        ratios = np.abs(gpu-cpu)/tolerance
        qualification = dict(reference_backend=backend, points=len(points),
                             max_error=float(np.max(np.abs(gpu-cpu))),
                             max_error_over_tolerance=float(np.max(ratios)),
                             absolute_tolerance=1e-10, relative_regret_tolerance=1e-10)
        if not np.isfinite(gpu).all() or not np.all(ratios <= 1):
            raise ValueError(f"F{function} D{dimension} GPU qualification failed: {qualification}")
        return GPUObjective(function,dimension,float(reference.optimum),
                            torch.as_tensor(reference.xopt,device=device),scorer,qualification)
