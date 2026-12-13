"""Paired reference-objective OFM evaluations. The archive stores native-coordinate hashes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

REAL = {"hpob", "protein", "uav"}
SYNTHETIC = {"bbob", "cec2020", "cec2022", "cec2026"}


def _digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


@lru_cache(maxsize=4)
def backend(assets, real):
    project = assets / "sources/workstation" / (
        "metabbo_realworld_20261106" if real else "metabbo_benchmark_v2_20261106")
    src = project / "src/metabbo_benchmark"
    # Both archived objective families have the same package name. Keep their
    # relative imports separate even when both are used within one GPU process.
    name = "_ofm_archive_" + hashlib.sha256(str(src).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(
        name, src / "__init__.py", submodule_search_locations=[str(src)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    load = importlib.import_module(name + ".config").load_config
    config = load(project / "configs" / ("realworld.toml" if real else "continuous_v2.toml"))
    if real:
        suites = config.suite_configs.copy()
        alternate = {
            "hpob": project / "data/HPO-B-main",
            "protein": assets / "sources/233/metabbo_realworld_20261106/src/metaevobox/environment/problem/SOO/PROTEIN_DOCKING/datafile",
        }
        for suite, path in alternate.items():
            if not suites[suite].data_path.is_dir() and path.is_dir():
                suites[suite] = replace(suites[suite], data_path=path)
        config = replace(config, suite_configs=suites)
    return config, importlib.import_module(name + ".problems")


@torch.inference_mode()
def rollout(model, cases, lo, hi, score, *, score_device=None):
    """Score initialization on the host. Optional device scoring starts with generation one."""
    from causal_population.inference import parent_midpoint
    from causal_population.precision import configure_precision

    dimension = cases[0]["dimension"]
    budget = cases[0]["budget"]
    n = model.config.population_size
    if n != 100 or not 1 <= dimension <= model.config.model_dim or budget < n or budget % n:
        raise ValueError("Expected N100, a native model dimension and a budget divisible by N")
    if any((c["dimension"], c["budget"]) != (dimension, budget) for c in cases):
        raise ValueError("All lanes must share dimension and budget")
    lo = np.broadcast_to(np.asarray(lo, dtype=np.float64), (dimension,))
    hi = np.broadcast_to(np.asarray(hi, dtype=np.float64), (dimension,))
    if not np.all(np.isfinite(lo) & np.isfinite(hi) & (hi > lo)):
        raise ValueError("Invalid native bounds")

    def checked_score(points):
        if not np.isfinite(points).all():
            raise ValueError("Nonfinite OFM proposal")
        values = np.asarray(score(points))
        if values.shape != points.shape[:2] or values.dtype != np.float64 or not np.isfinite(values).all():
            raise ValueError("Expected a finite FP64 fitness for every live point")
        return values

    device = next(model.parameters()).device
    dtype = getattr(model, "inference_amp_dtype", "float32")
    configure_precision(dtype)
    initial = np.stack([np.random.default_rng(c["seed"]).uniform(lo, hi, (n, dimension)) for c in cases])
    values = checked_score(initial)
    # The first 100 fitnesses are computed BEFORE the coordinate cast in the archived protocol.
    x = torch.as_tensor((2 * (initial - lo) / (hi - lo) - 1).astype(np.float32), device=device)
    y = torch.as_tensor(values, device=device)
    lanes = np.arange(len(cases))
    indices = np.argmin(values, axis=1)
    best = values[lanes, indices].copy()
    best_x = initial[lanes, indices].copy()
    device_fe = 0
    if score_device is not None:
        lower = torch.tensor(lo, device=device)
        span = torch.tensor(hi - lo, device=device)
        best_values = torch.as_tensor(best, device=device)
        best_points = torch.as_tensor(best_x, device=device)
        lane_ids = torch.arange(len(cases), device=device)
        valid = torch.ones((), dtype=torch.bool, device=device)
    summaries = [dict(initial_sha256=_digest(row), initial_fitness_sha256=_digest(fit),
                      noise_seed=c["seed"], initial_population=n)
                 for row, fit, c in zip(initial, values, cases)]
    rng = [torch.Generator(device=device).manual_seed(c["seed"]) for c in cases]
    dims = torch.full((len(cases),), dimension, device=device, dtype=torch.long)
    padded = x.new_zeros((len(cases), 1, n, model.config.model_dim))
    alive = torch.ones((len(cases), 1, n), device=device, dtype=torch.bool)
    cache = None
    # Keep the BF16 weight-cast cache across generation calls. Scoring and
    # sampling use the archived dtype outside autocast.
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=device.type == "cuda" and dtype == "bf16"):
        for _ in range(n, budget, n):
            padded[:, 0, :, :dimension] = x
            prediction = model(padded, y[:, None], dims, cache=cache, use_cache=True, alive_mask=alive)
            with torch.autocast(device_type=device.type, enabled=False):
                cache = prediction["cache"]
                mean = prediction["relative_mean"][:, 0, :, :dimension]
                std = (0.5 * prediction["relative_log_var"][:, 0, :, :dimension]).exp()
                noise = torch.stack([torch.randn((n, dimension), device=device, generator=g) for g in rng])
                proposed = parent_midpoint(x + prediction["delta_scale"][:, 0, None, :dimension] *
                                           (mean + std * noise), x)
                if score_device is None:
                    host = proposed.double().cpu().numpy()
                    if np.any(np.abs(host) > 1):
                        raise ValueError("Out-of-domain OFM proposal after boundary repair")
                    physical = lo + (host + 1) * (hi - lo) / 2
                    values = checked_score(physical)
                    indices = np.argmin(values, axis=1)
                    improved = values[lanes, indices] < best
                    best[improved] = values[lanes, indices][improved]
                    best_x[improved] = physical[lanes, indices][improved]
                    fitness = torch.as_tensor(values, device=device)
                else:
                    physical = lower + (proposed.double() + 1) * span / 2
                    fitness = score_device(physical)
                    if fitness.shape != y.shape or fitness.dtype != torch.float64 or fitness.device != device:
                        raise ValueError("Expected a device-local FP64 fitness for every candidate")
                    # Keep errors sticky even for proposals that selection discards.
                    valid &= (proposed.abs() <= 1).all() & torch.isfinite(fitness).all()
                    device_fe += fitness.shape[1]
                    generation_best, indices = fitness.min(dim=1)
                    improved = generation_best < best_values
                    best_points = torch.where(improved[:, None], physical[lane_ids, indices], best_points)
                    best_values = torch.minimum(best_values, generation_best)
                x = torch.where((fitness <= y)[..., None], proposed, x)
                y = torch.minimum(y, fitness)
    if score_device is not None:
        if not valid.item():
            raise ValueError("Nonfinite fitness or invalid OFM proposal during device scoring")
        if n + device_fe != budget:
            raise RuntimeError("Device evaluator FE disagrees with the search budget")
        best = best_values.cpu().numpy()
        best_x = best_points.cpu().numpy()
    if not np.array_equal(y.amin(1).cpu().numpy(), best):
        raise RuntimeError("Model and real objective disagree about the final best")
    for row, final in zip(summaries, best):
        row.update(FE=budget, best_raw=float(final), history_length=budget // n - 1)
        if score_device is not None:
            row.update(initial_fe=n, gpu_fe=device_fe)
    return summaries, best_x


def evaluate(model, cases, *, assets, cpus, synthetic_backend="cpu"):
    """Run independent repeats of one archive low-dimensional problem."""
    if not cases:
        return []
    c = cases[0]
    suite = c["suite"]
    if synthetic_backend not in {"cpu", "cuda"}:
        raise ValueError(f"Unknown synthetic fitness backend {synthetic_backend}")
    if suite not in REAL | SYNTHETIC or any(
            (r["suite"], r["function"], r["instance"]) != (suite, c["function"], c["instance"])
            for r in cases):
        raise ValueError("A low-dimensional batch must use a single supported objective")
    cfg, module = backend(Path(assets).resolve(), suite in REAL)
    instance = int(c["instance"]) if suite == "bbob" else None
    fid, d = int(c["function"]), c["dimension"]
    if any(cfg.seed_for(fid, instance, r["repeat"]) != r["seed"] or cfg.budget != r["budget"] for r in cases):
        raise ValueError("Case budget or seed disagrees with the archived protocol")
    problems = [module.make_problem(cfg, suite, fid, instance, d) for _ in cases]
    score_device = None
    if suite in SYNTHETIC and synthetic_backend == "cuda":
        from .synthetic_gpu import make_scorer

        device = next(model.parameters()).device
        if device.type != "cuda":
            raise ValueError("CUDA synthetic fitness requires a CUDA policy")
        score_device = make_scorer(Path(assets).resolve(), suite, fid, d, instance, device)
    with ThreadPoolExecutor(max_workers=max(1, min(cpus, len(cases)))) as pool:
        def score(points):
            return np.stack(list(pool.map(lambda pair: pair[0].eval(pair[1]), zip(problems, points))))
        rows, winners = rollout(model, cases, problems[0].lb, problems[0].ub, score, score_device=score_device)
    for row, problem, winner in zip(rows, problems, winners):
        if score_device is not None:
            if row["initial_fe"] != problem.evaluations or row["FE"] != problem.evaluations + row["gpu_fe"]:
                raise RuntimeError("CPU and GPU evaluation counts disagree with the search budget")
            # One independent reference call after search. It cannot change the
            # optimizer's choices, best_raw, or the search FE count.
            problem.reset()
            reference = float(problem.eval(winner))
            tolerance = 1e-10 + 1e-10 * abs(reference - float(problem.optimum))
            if abs(reference - row["best_raw"]) > tolerance:
                raise RuntimeError(
                    f"{suite} F{fid} D{d} seed {row['noise_seed']}: CPU winner {reference} and "
                    f"GPU search best {row['best_raw']} differ beyond tolerance {tolerance}"
                )
            row.update(objective_backend="cuda_fp64", cpu_winner_raw=reference, diagnostic_fe=problem.evaluations)
        else:
            if row["FE"] != problem.evaluations or row["best_raw"] != problem.best_raw:
                raise RuntimeError("Native evaluator FE or best value disagrees")
            if suite in SYNTHETIC:
                row["objective_backend"] = "cpu_reference"
        row["optimum"] = None if problem.optimum is None else float(problem.optimum)
    return rows
