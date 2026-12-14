from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import time
from typing import Any

import numpy as np


EVOSAX_VERSION = "0.3.1"
EVOTF_CHECKPOINT_VARIANT = "2024_03_SNES_small"
EVOTF_CONTEXT_LENGTH = 100


@dataclass(frozen=True)
class EvoTFRunResult:
    fes: int
    generations: int
    elapsed_seconds: float
    fe: np.ndarray
    best_raw: np.ndarray
    regret: np.ndarray
    optimum: float | None
    population_size: int
    context_length: int
    checkpoint: str
    checkpoint_variant: str
    num_network_params: int
    jax_version: str
    flax_version: str
    jax_device: str
    final_std_min: float
    final_std_max: float


@dataclass(frozen=True)
class _Runtime:
    algorithm: Any
    params: Any
    device: Any


# A run-matrix worker executes many tasks serially. Reusing one EvoTF object per
# static shape lets JAX reuse its compiled init/ask/tell executables instead of
# recompiling for every function, instance, or repeat.
_RUNTIME_CACHE: dict[tuple[int, int, int, str, str], _Runtime] = {}


def _jax_device(requested: str):
    import jax

    normalized = requested.lower()
    platform = "gpu" if normalized.startswith(("cuda", "gpu")) else normalized
    if platform not in {"cpu", "gpu"}:
        raise ValueError(
            f"EvoTF supports execution devices 'cpu' and 'cuda:<id>'; got {requested!r}"
        )
    try:
        devices = jax.devices(platform)
    except RuntimeError as error:
        devices = []
        backend_error = error
    else:
        backend_error = None
    if not devices:
        detail = "" if backend_error is None else f" ({backend_error})"
        raise RuntimeError(
            f"EvoTF requested {requested!r}, but JAX has no {platform} device{detail}. "
            "Install a CUDA-enabled jaxlib build or run with --device cpu."
        )
    # run-multi-gpu gives each child exactly one visible physical GPU and passes
    # cuda:0, so choosing the first visible JAX device matches the PyTorch rule.
    return devices[0]


def _runtime(
    *,
    dimension: int,
    population_size: int,
    context_length: int,
    checkpoint: Path,
    requested_device: str,
) -> _Runtime:
    import jax
    import jax.numpy as jnp
    from evosax.algorithms.distribution_based import EvoTF_ES

    device = _jax_device(requested_device)
    cache_key = (
        dimension,
        population_size,
        context_length,
        str(checkpoint.resolve()),
        str(device),
    )
    cached = _RUNTIME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    with jax.default_device(device):
        algorithm = EvoTF_ES(
            population_size=population_size,
            solution=jnp.zeros(dimension, dtype=jnp.float32),
            max_context_len=context_length,
            params_path=str(checkpoint),
        )
        params = algorithm.default_params
    runtime = _Runtime(algorithm=algorithm, params=params, device=device)
    _RUNTIME_CACHE[cache_key] = runtime
    return runtime


def run_evotf(
    *,
    problem,
    seed: int,
    budget: int,
    generation_cap: int,
    population_size: int,
    checkpoint: Path,
    requested_device: str,
    compilation_cache: Path | None = None,
    context_length: int = EVOTF_CONTEXT_LENGTH,
) -> EvoTFRunResult:
    """Run the evosax EvoTF ask/evaluate/tell loop within problem bounds.

    The initial mean is sampled uniformly from the benchmark bounds. EvoTF's
    native ``std_init=1.0`` and Gaussian sampling are preserved. As in evosax's
    official BBOB example, each sampled population is clipped to the benchmark
    bounds before both objective evaluation and ``tell``. Passing the same
    repaired population to both operations keeps EvoTF's solution and
    distribution features consistent and prevents out-of-domain samples from
    overflowing large-scale objectives such as CEC2013.
    """
    if population_size <= 0:
        raise ValueError("EvoTF population_size must be positive")
    if budget < population_size:
        raise ValueError(
            f"EvoTF needs at least one full population ({population_size} FE); "
            f"budget is {budget}"
        )
    max_generations = min(generation_cap, budget // population_size)
    if max_generations <= 0:
        raise ValueError("EvoTF generation limit permits no complete generation")

    # This must be set before importing JAX so that restart runs can reuse
    # compiled executables. An explicit user setting always wins.
    if compilation_cache is not None:
        os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(compilation_cache))
    # BBOBv1/MVBBOBv1 evaluate with PyTorch in the same process. Do not let JAX
    # reserve most of the GPU before the objective allocates its tensors.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import flax
    import jax
    import jax.numpy as jnp

    runtime = _runtime(
        dimension=problem.dim,
        population_size=population_size,
        context_length=context_length,
        checkpoint=checkpoint,
        requested_device=requested_device,
    )
    lower = np.broadcast_to(np.asarray(problem.lb, dtype=np.float64), (problem.dim,))
    upper = np.broadcast_to(np.asarray(problem.ub, dtype=np.float64), (problem.dim,))
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("EvoTF requires finite benchmark bounds for mean initialization")
    if np.any(lower >= upper):
        raise ValueError("EvoTF requires lower bounds strictly below upper bounds")

    problem.reset()
    with jax.default_device(runtime.device):
        lower_device = jnp.asarray(lower, dtype=jnp.float32)
        upper_device = jnp.asarray(upper, dtype=jnp.float32)
        key = jax.random.key(seed)
        key, mean_key, init_key = jax.random.split(key, 3)
        mean = jax.random.uniform(
            mean_key,
            shape=(problem.dim,),
            minval=lower_device,
            maxval=upper_device,
        )

        started = time.perf_counter()
        state = runtime.algorithm.init(init_key, mean, runtime.params)
        fe_trace: list[int] = []
        best_trace: list[float] = []

        for _ in range(max_generations):
            key, ask_key, tell_key = jax.random.split(key, 3)
            population, state = runtime.algorithm.ask(
                ask_key, state, runtime.params
            )
            population = jnp.clip(population, lower_device, upper_device)
            population_host = np.asarray(
                jax.device_get(population), dtype=np.float64
            )
            if not np.all(np.isfinite(population_host)):
                raise FloatingPointError("EvoTF generated a NaN/Inf population")

            fitness_host = np.asarray(
                problem.eval(population_host), dtype=np.float64
            ).reshape(-1)
            if fitness_host.shape != (population_size,):
                raise ValueError(
                    "EvoTF objective returned shape "
                    f"{fitness_host.shape}; expected ({population_size},)"
                )
            if not np.all(np.isfinite(fitness_host)):
                raise FloatingPointError("EvoTF received NaN/Inf fitness")

            fitness = jax.device_put(
                jnp.asarray(fitness_host, dtype=jnp.float32), runtime.device
            )
            state, _ = runtime.algorithm.tell(
                tell_key, population, fitness, state, runtime.params
            )
            fe_trace.append(problem.evaluations)
            best_trace.append(float(problem.best_raw))

        # JAX dispatch is asynchronous. Synchronize before recording elapsed
        # time and before the next benchmark task can reuse this runtime.
        jax.block_until_ready(state.mean)
        jax.block_until_ready(state.std)
        elapsed = time.perf_counter() - started

    fe = np.asarray(fe_trace, dtype=np.int64)
    best_raw = np.asarray(best_trace, dtype=np.float64)
    optimum = None if problem.optimum is None else float(problem.optimum)
    regret = (
        np.full(best_raw.shape, np.nan, dtype=np.float64)
        if optimum is None
        else best_raw - optimum
    )
    final_std = np.asarray(jax.device_get(state.std), dtype=np.float64)
    if not np.all(np.isfinite(final_std)):
        raise FloatingPointError("EvoTF ended with a NaN/Inf search standard deviation")

    return EvoTFRunResult(
        fes=int(problem.evaluations),
        generations=max_generations,
        elapsed_seconds=elapsed,
        fe=fe,
        best_raw=best_raw,
        regret=regret,
        optimum=optimum,
        population_size=population_size,
        context_length=context_length,
        checkpoint=checkpoint.name,
        checkpoint_variant=(
            EVOTF_CHECKPOINT_VARIANT
            if checkpoint.name == f"{EVOTF_CHECKPOINT_VARIANT}.pkl"
            else checkpoint.stem
        ),
        num_network_params=int(runtime.algorithm.num_network_params),
        jax_version=jax.__version__,
        flax_version=flax.__version__,
        jax_device=str(runtime.device),
        final_std_min=float(np.min(final_std)),
        final_std_max=float(np.max(final_std)),
    )
