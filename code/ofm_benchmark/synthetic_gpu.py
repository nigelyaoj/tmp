"""Batched FP64 scoring with parameters from the paired OFM benchmark assets."""
from functools import lru_cache
import importlib
from pathlib import Path

import torch

from evaluation.gpu_bbob import make_bbob_gpu
from evaluation.gpu_cec import _install_torch_cancellation_sums, _make_2020, _make_2026


def _cec_scorer(assets, suite, function, dimension, device):
    from .lowdim import backend

    # Construct a separate instance so moving its constants to the device
    # leaves the CPU evaluator for initial populations untouched.
    _, problems = backend(assets, real=False)
    module = importlib.import_module(f"{problems.__package__}.benchmarks.{suite}")
    source = getattr(module, f"create_{suite}_problem")(function, dimension)
    if suite == "cec2020":
        return _make_2020(source, device)
    if suite == "cec2026":
        return _make_2026(module, source, device)

    # CEC2022 already uses torch. Match the scaling-law scorer's reduction
    # order for the components sensitive to cancellation close to the optimum.
    for attr in ("OShift", "M", "SS"):
        value = getattr(source, attr)
        if value is not None:
            setattr(source, attr, value.to(device))
    if source.func_num in (6, 7, 8, 10, 12):
        _install_torch_cancellation_sums(source)
    return source.func


def make_scorer(assets, suite, function, dimension, instance, device):
    """Return a callable mapping native FP64 [repeats, population, D] to raw fitness."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _cached_scorer(Path(assets).resolve(), suite, int(function), int(dimension), instance, device)


@lru_cache(maxsize=16)
def _cached_scorer(assets, suite, function, dimension, instance, device):
    if suite == "bbob":
        objective = make_bbob_gpu(assets, function, dimension, instance, device)
    elif suite in ("cec2020", "cec2022", "cec2026") and instance is None:
        objective = _cec_scorer(assets, suite, function, dimension, device)
    else:
        raise ValueError(f"Unsupported paired synthetic benchmark {suite}, instance {instance}")

    def score(points):
        if points.ndim != 3 or points.shape[-1] != dimension:
            raise ValueError(f"Expected [repeats, population, {dimension}] points")
        if points.dtype != torch.float64 or points.device != device:
            raise ValueError(f"Expected FP64 points on {device}")
        rows = points.reshape(-1, dimension)
        raw = objective(rows)
        if raw.shape != (len(rows),) or raw.dtype != torch.float64 or raw.device != device:
            raise RuntimeError(f"Unexpected {suite} objective output {raw.shape}, {raw.dtype}, {raw.device}")
        return raw.reshape(points.shape[:2])

    return score
