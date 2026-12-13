"""Real-valued benchmark adapters. Objectives are evaluated on the CPU in FP64."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib
import importlib.metadata
from importlib.machinery import ModuleSpec
from pathlib import Path
import sys
from types import ModuleType
from typing import Callable

import numpy as np

from .asset_files import assets_identity, sha256

# The first two suites have non-sequential offsets. CEC2026 reads its offset
# from the source implementation, after public-to-competition ID translation.
CEC2020_OPT = (100, 1100, 700, 1900, 1700, 1600, 2100, 2200, 2400, 2500)
CEC2022_OPT = (300, 400, 600, 800, 900, 1800, 2000, 2200, 2300, 2400, 2600, 2700)
DIMENSIONS = (10, 30, 50, 70, 100)


@dataclass(frozen=True)
class Problem:
    lower: np.ndarray
    upper: np.ndarray
    optimum: float
    _objective: Callable[[np.ndarray], np.ndarray]

    def evaluate(self, rows: np.ndarray) -> np.ndarray:
        points = np.asarray(rows, dtype=np.float64)
        if points.ndim != 2 or points.shape[1:] != self.lower.shape or not np.isfinite(points).all():
            raise ValueError(f"Expected finite [N,{len(self.lower)}] coordinates")
        if len(points) == 0:
            return np.empty(0, dtype=np.float64)
        values = np.asarray(self._objective(points), dtype=np.float64)
        if values.shape != (len(points),) or not np.isfinite(values).all():
            raise ValueError(f"Expected one finite fitness per row; got shape {values.shape}")
        return values


@lru_cache(maxsize=None)
def _asset_package(root: Path) -> str:
    assets_identity(root, verify=True)
    name = "_am_eval_assets_" + sha256(str(root).encode())[:20]
    # Create a private namespace package so each frozen implementation can
    # use ordinary relative imports without modifying global import paths.
    module = ModuleType(name)
    module.__path__ = [str(root)]
    module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
    module.__spec__.submodule_search_locations = module.__path__
    sys.modules[name] = module
    return name


@lru_cache(maxsize=1)
def _ioh():
    import ioh
    if importlib.metadata.version("ioh") != "0.3.22":
        raise RuntimeError("The checkpoint benchmark uses ioh==0.3.22.")
    return ioh


def make_problem(assets: str | Path, suite: str, function: str | int, dimension: int, instance: int | None) -> Problem:
    """Return an independent objective for the specified fixed landscape."""
    if suite == "ood300":
        label = str(function)
        if (len(label) != 4 or label[0] not in "ABC" or not label[1:].isdigit()
                or not 1 <= int(label[1:]) <= 100 or instance is None or instance < 1 or dimension not in DIMENSIONS):
            raise ValueError(f"Invalid OOD300 problem {(function, dimension, instance)}")
        package = _asset_package(Path(assets).resolve())
        surface = importlib.import_module(f"{package}.ood.{label[0]}.surface")
        source = surface.load_problem(label, dimension, instance)
        return Problem(source.lower_bounds, source.upper_bounds, 0.0, source)
    number = int(function)
    if suite == "bbob":
        if not 1 <= number <= 24 or instance is None or instance < 1 or dimension not in DIMENSIONS:
            raise ValueError(f"Invalid BBOB problem {(function, dimension, instance)}")
        ioh = _ioh()
        source = ioh.get_problem(fid=number, instance=instance, dimension=dimension, problem_class=ioh.ProblemClass.BBOB)
        return Problem(
            np.array(source.bounds.lb, dtype=np.float64), np.array(source.bounds.ub, dtype=np.float64),
            float(source.optimum.y), lambda rows: source(rows.tolist()),
        )
    if instance not in (None, 1):
        raise ValueError(f"{suite} has one fixed landscape")
    if suite == "cec2020":
        valid = 1 <= number <= 10 and dimension in (5, 10, 15, 20) and not (dimension == 5 and number in (6, 7))
    elif suite == "cec2022":
        valid = 1 <= number <= 12 and dimension in (10, 20)
    elif suite == "cec2026":
        valid = 1 <= number <= 29 and dimension == 30
    else:
        raise ValueError(f"Unknown suite {suite}")
    if not valid:
        raise ValueError(f"Unsupported fixed 233 benchmark case: {suite} F{number} D{dimension}")

    package = _asset_package(Path(assets).resolve())
    module = importlib.import_module(f"{package}.cec.{suite}")
    source = getattr(module, f"create_{suite}_problem")(number, dimension)
    objective = source.func
    if suite == "cec2022":
        import torch
        def objective(rows):
            return source.func(torch.as_tensor(rows, device="cpu", dtype=torch.float64)).detach().numpy()
        optimum = CEC2022_OPT[number - 1]
    elif suite == "cec2020":
        optimum = CEC2020_OPT[number - 1]
    else:
        optimum = source.optimum
    return Problem(np.full(dimension, source.lb), np.full(dimension, source.ub), float(optimum), objective)
