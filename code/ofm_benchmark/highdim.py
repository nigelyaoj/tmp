"""Random balanced CCGA with a fresh, single-generation OFM proposal per group visit.

The outer optimiser owns the evaluated full-dimensional context and plus-selection.
The policy only sees contextual parent scores and coordinates within the active group.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np

from .highdim_backends import digest, objective


def balanced_groups(dimension, rng):
    count = (dimension + 99) // 100
    # The archive draws a permutation, then canonically orders the resulting sets.
    groups = [np.sort(g) for g in np.array_split(rng.permutation(dimension), count)]
    return sorted(groups, key=lambda g: int(g[0]))


@dataclass
class Proposal:
    parent: np.ndarray
    fitness: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    seed: int


def search(case, lower, upper, *, population=100):
    """Yield a whole-population score request or an independent group proposal."""
    seed, dim, budget = (int(case[k]) for k in ("seed", "dimension", "budget"))
    if budget < population or budget % population:
        raise ValueError("High-dimensional budgets must fund complete populations")
    group_rng = np.random.default_rng(seed ^ 0xA2F15EED)
    storage = np.random.default_rng(seed).uniform(lower, upper, size=(population, dim))
    y = yield storage
    best_idx = int(y.argmin())
    context = storage[best_idx].copy()
    best = float(y[best_idx])
    init_x_hash, init_y_hash = digest(storage), digest(y)
    fe = population
    parent_fe = child_fe = calls = cycles = 0

    while fe < budget:
        cycles += 1
        for group in balanced_groups(dim, group_rng):
            if fe == budget:
                break
            parent = storage[:, group].copy()
            full = np.repeat(context[None], population, axis=0)
            full[:, group] = parent
            y = yield full
            fe += population
            parent_fe += population
            values, vectors = y, parent
            if fe < budget:
                calls += 1
                request = Proposal(parent, y, lower[group], upper[group], seed + 104729 * calls)
                child = np.asarray((yield request), dtype=np.float64)
                if child.shape != parent.shape or not np.isfinite(child).all():
                    raise ValueError("Invalid high-dimensional group proposal")
                if (child < request.lower).any() or (child > request.upper).any():
                    raise ValueError("Group proposal violates native objective bounds")
                full[:, group] = child
                child_y = yield full   # exact same frozen context as the parents
                fe += population
                child_fe += population
                values = np.concatenate((y, child_y))
                vectors = np.concatenate((parent, child))
                storage[:, group] = vectors[np.argsort(values, kind="stable")[:population]]
            idx = int(values.argmin())
            if values[idx] < best:
                best = float(values[idx])
                context[group] = vectors[idx]
    return dict(FE=fe, best_raw=best, initial_fe=population, parent_fe=parent_fe,
                child_fe=child_fe, model_calls=calls, cycles=cycles,
                initial_sha256=init_x_hash, initial_fitness_sha256=init_y_hash)


def predict(model, requests):
    """Use native checkpoint precision, no temporal cache, fixed-slot H1, archived noise."""
    import torch
    from causal_population.precision import configure_precision

    device = next(model.parameters()).device
    dtype = model.inference_amp_dtype
    configure_precision(dtype)
    cap = model.config.model_dim
    slots = model.config.population_size
    if (cap, slots) != (100, 100):
        raise ValueError("The high-dimensional random-group benchmark uses N100 and group cap 100")
    x = np.zeros((len(requests), slots, cap), dtype=np.float32)
    dims = []
    for i, r in enumerate(requests):
        width = r.parent.shape[1]
        dims.append(width)
        x[i, :, :width] = np.clip(2 * (r.parent - r.lower) / (r.upper - r.lower) - 1, -1, 1)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16,
                                                enabled=dtype == "bf16" and device.type == "cuda"):
        result = model(torch.as_tensor(x[:, None], device=device),
                       torch.as_tensor(np.stack([r.fitness for r in requests])[:, None], device=device),
                       torch.as_tensor(dims, device=device), use_cache=False, collect_moe_stats=False)
        mu, logvar, scale = (result[k][:, 0].double().cpu().numpy()
                             for k in ("relative_mean", "relative_log_var", "delta_scale"))
    children = []
    for i, (r, width) in enumerate(zip(requests, dims)):
        parent = x[i].astype(np.float64)
        # Per-visit CPU RNG and the full padded shape also matter for D905.
        eps = np.random.default_rng(r.seed).standard_normal((slots, cap))
        raw = parent + scale[i][None] * (mu[i] + np.exp(0.5 * logvar[i]) * eps)
        repaired = np.where(raw < -1, (parent - 1) * .5,
                            np.where(raw > 1, (parent + 1) * .5, raw))
        normalized = repaired[:, :width].clip(-1, 1).astype(np.float32).astype(np.float64)
        children.append(np.clip(r.lower + (normalized + 1) * (r.upper - r.lower) / 2,
                                r.lower, r.upper))
    return children


def run_cases(cases, problems, proposer, pool=None):
    """Batch across repeats, each with independent state, FE ledger and group/noise streams."""
    if len(cases) != len(problems) or not cases:
        raise ValueError("Expected one objective entry per case")
    searches = [search(c, p.lower_bounds, p.upper_bounds) for c, p in zip(cases, problems)]
    requests = [next(s) for s in searches]
    unique = {id(p): p for p in problems}
    physical_start = sum(p.evaluations for p in unique.values())
    while True:
        if isinstance(requests[0], Proposal):
            responses = proposer(requests)
        else:
            def score(pair):
                p, x = pair
                y = np.asarray(p.eval_many(x), dtype=np.float64)
                if y.shape != (len(x),) or not np.isfinite(y).all():
                    raise ValueError("Invalid benchmark scores")
                return y
            if len(unique) == 1 and len(requests) > 1:
                # BBOB repeats share an immutable objective. Score their full
                # points together to amortize native/CUDA transfers; split in
                # repeat order without changing any search state or FE count.
                sizes = [len(x) for x in requests]
                values = score((problems[0], np.concatenate(requests, axis=0)))
                responses = np.split(values, np.cumsum(sizes)[:-1])
            else:
                responses = list((pool.map if pool else map)(score, zip(problems, requests)))
        if len(responses) != len(requests):
            raise RuntimeError("Incomplete score or proposal batch")
        requests = []
        completed = []
        for s, response in zip(searches, responses):
            try:
                requests.append(s.send(response))
            except StopIteration as done:
                completed.append(done.value)
        if completed:
            if requests:
                raise RuntimeError("Mixed budgets in a high-dimensional batch")
            observed = sum(p.evaluations for p in unique.values()) - physical_start
            if observed != sum(r["FE"] for r in completed):
                raise RuntimeError("Physical and algorithm FE ledgers disagree")
            return completed


def evaluate(model, cases, *, assets, cpus):
    """Evaluate repeats of a single archived objective with a shared forward per group."""
    if not cases:
        return []
    def key(c):
        return c["suite"], int(c["function"]), int(c["instance"]), int(c["dimension"]), int(c["budget"])
    suite, fid, instance, dim, budget = key(cases[0])
    if any(key(c) != key(cases[0]) for c in cases):
        raise ValueError("Group high-dimensional cases by suite, function, instance, D and budget")
    valid = ((suite == "bbob" and 1 <= fid <= 24 and dim in (500, 1000, 3000, 5000))
             or (suite == "cec2013-lsgo" and 1 <= fid <= 15 and dim == (905 if fid in (13, 14) else 1000)))
    if not valid or instance != 1 or budget != 100 * dim or cpus < 1:
        raise ValueError("Case disagrees with the high-dimensional benchmark protocol")
    import torch

    device = next(model.parameters()).device
    with ExitStack() as stack:
        # BBOB matrices at D5000 are large. Share construction across all these
        # repeats, score consecutively, batch the forwards. CEC instances keep
        # mutable intermediate arrays and must be private to each parallel lane.
        problems = []
        for i in range(len(cases)):
            if suite == "bbob" and i:
                problems.append(problems[0])
            else:
                p, backend = stack.enter_context(objective(assets, suite, fid, instance, dim, device))
                problems.append(p)
        pool = None
        if suite == "cec2013-lsgo" and min(len(cases), cpus) > 1:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=min(cpus, len(cases))))
        # Retain autocast's converted immutable weights across all group visits.
        # predict() still owns its precision policy and per-visit noise stream.
        stack.enter_context(torch.inference_mode())
        stack.enter_context(torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and model.inference_amp_dtype == "bf16"))
        rows = run_cases(cases, problems, lambda batch: predict(model, batch), pool)
        for row, p in zip(rows, problems):
            row.update(optimum=p.optimum, objective_backend=backend)
        return rows
