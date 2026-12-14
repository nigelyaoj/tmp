"""Per-group proposals. All randomness is keyed by the original optimizer seed."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from . import METHODS, ROOT, VENDOR
from metabbo_benchmark.algorithms import ALGORITHMS, load_agent, load_optimizer
from metabbo_benchmark.config import load_config
from metabbo_benchmark.metadistill_runner import _build_optimizer
from metadistill.settings import configure_device

Score = Callable[[torch.Tensor], torch.Tensor]
DTYPE = torch.float64


@lru_cache(None)
def checkpoint(method: str) -> Path:
    record = json.loads((ROOT/"models/manifest.json").read_text())[METHODS[method]]
    path = ROOT / "models" / record["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Invalid checkpoint or unresolved Git LFS pointer: {path}")
    return path


@lru_cache(None)
def config():
    return replace(load_config(VENDOR/"configs/continuous_v2.toml"), device="cpu")


@lru_cache(None)
def model(method: str, device: str):
    path = checkpoint(method)
    spec = ALGORITHMS[METHODS[method]]
    if method in {"gleet", "rlepso"}:
        return load_agent(spec, config(), 100)
    if spec.ssft_interval is not None:
        raise ValueError("Stateful test-time training requires a separate per-repeat model")
    return _build_optimizer(spec=spec, checkpoint=path, dimension=100, seed=0,
                            execution_device=device, needs_grad=False)[0]


def initial(seeds: list[int], size: int) -> torch.Tensor:
    # The original CPU adapter resets the global RNG again after this draw.
    return torch.stack([torch.rand((size, 100), generator=torch.Generator().manual_seed(seed),
                                   dtype=DTYPE) for seed in seeds]) * 10. - 5.


def repair(x: torch.Tensor) -> torch.Tensor:
    return x.nan_to_num(nan=0., posinf=5., neginf=-5.).clamp(-5., 5.)


def run_pom(method: str, seeds: list[int], generations: int, score: Score, device: str) -> None:
    configure_device(device)
    net = model(method, device)
    if net.selmod != "1-to-1" or net.cr_policy != "learned":
        raise ValueError("Only the two frozen POM configurations are supported")
    x = initial(seeds, 100).to(device)
    y = score(x)
    generators = [torch.Generator().manual_seed(seed) for seed in seeds]
    eye = torch.eye(100, device=device, dtype=torch.bool)
    for _ in range(1, generations):
        # Draw in native per-lane order: mutation mask, crossover uniform, Gumbel noise.
        draws = []
        for g in generators:
            mask = torch.rand((100, 100), dtype=DTYPE, generator=g)
            uniform = torch.rand((100, 100, 1), dtype=DTYPE, generator=g)
            gumbel = -torch.empty((100, 100, 2), dtype=DTYPE).exponential_(generator=g).log()
            draws.append((mask, uniform, gumbel))
        mask, uniform, gumbel = [torch.stack(batch).to(device) for batch in zip(*draws)]
        order = y.argsort(dim=1)
        x = x.gather(1, order[..., None].expand_as(x))
        y = y.gather(1, order)
        tokens = net.genGBMutToken(y, net.ranks)
        hidden = net.agen.w(tokens)
        q, k = net.agen.fq1(hidden), net.agen.fk1(hidden)
        scale = torch.tensor(k.shape[-1], device=device, dtype=DTYPE).sqrt()
        weights = torch.tanh((q @ k.transpose(1, 2)) / scale) * ((mask >= .5) | eye)
        mutant = net._apply_mut_scale(weights, popsize=100) @ x
        sim = net.genCrRankTokenWithoutFit(x, mutant)
        cr = net.crgen(torch.cat((tokens, sim), -1))[:, :, None, :].expand_as(uniform)
        # Same hard Gumbel-softmax decision and first-index tie handling.
        logits = torch.cat((cr, uniform), -1) + gumbel
        keep = logits.softmax(-1).argmax(-1) == 0
        trial = repair(keep * x + (~keep) * mutant)
        values = score(trial)
        better = values < y
        x = torch.where(better[..., None], trial, x)
        y = torch.where(better, values, y)


def run_lde(seeds: list[int], generations: int, score: Score) -> None:
    configure_device("cpu")
    net = model("lde", "cpu")
    x = initial(seeds, 200)
    y = score(x)
    if generations == 1:
        return
    # The frozen LDE samples actions from the global RNG *after* constructing
    # its LSTM + two linear layers. Each parameter is initialized once by uniform_.
    generators = [torch.Generator().manual_seed(s) for s in seeds]
    action_rng = [torch.Generator().manual_seed(s) for s in seeds]
    for g in action_rng:
        torch.rand((sum(p.numel() for p in net.controller.parameters()),), dtype=DTYPE, generator=g)
    b, n = y.shape
    hidden = torch.zeros((b, net.hidden_dim), dtype=DTYPE)
    state = (hidden, hidden.clone())
    hist = []
    for _ in range(1, generations):
        norm = (y - y.amin(1, keepdim=True)) / (y.amax(1, keepdim=True) - y.amin(1, keepdim=True) + 1e-8)
        bins = (norm * net.n_bins).long().clamp(0, net.n_bins-1)
        h = torch.zeros((b, net.n_bins), dtype=DTYPE).scatter_add_(1, bins, torch.ones_like(y)) / n
        prev = torch.stack(hist[-net.hist_window:]).mean(0) if hist else torch.zeros_like(h)
        hist.append(h)
        fmu, crmu, state = net.controller(torch.cat((h, prev, norm), 1), state)
        trials = []
        for i, (g, action) in enumerate(zip(generators, action_rng)):
            f = torch.normal(fmu[i], net.policy_sigma, generator=action).clamp(0,1)
            cr = torch.normal(crmu[i], net.policy_sigma, generator=action).clamp(0,1)
            net._rng = g
            v = net._mutation_current_to_pbest(x[i], y[i], f)
            cross = torch.rand((n, 100), generator=g, dtype=DTYPE) < cr[:, None]
            cross[torch.arange(n), torch.randint(0, 100, (n,), generator=g)] = True
            trials.append(torch.where(cross, v, x[i]))
        trial = repair(torch.stack(trials))
        values = score(trial)
        better = values < y
        x = torch.where(better[..., None], trial, x)
        y = torch.where(better, values, y)


def run_evotf(seeds: list[int], generations: int, score: Score, device: str) -> None:
    import jax
    # Keep the CPU backend synchronous across repeated group resets. On bmi5
    # asynchronous dispatch intermittently crashed inside device_get(pop).
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    import jax.numpy as jnp
    from metabbo_benchmark.evotf_runner import _runtime
    rt = _runtime(dimension=100, population_size=100, context_length=100,
                  checkpoint=checkpoint("evotf"), requested_device=device)
    algo, params = rt.algorithm, rt.params
    with jax.default_device(rt.device):
        lo, hi = jnp.full((100,), -5., jnp.float32), jnp.full((100,), 5., jnp.float32)
        lanes = []
        for seed in seeds:
            key, mk, ik = jax.random.split(jax.random.key(seed), 3)
            mean = jax.random.uniform(mk, (100,), minval=lo, maxval=hi)
            lanes.append((key, algo.init(ik, mean, params)))
        for gen in range(generations):
            pending, points = [], []
            for key, state in lanes:
                key, ask, tell = jax.random.split(key, 3)
                pop, state = algo.ask(ask, state, params)
                pop = jnp.clip(pop, lo, hi)
                pending.append((key, tell, pop, state))
                points.append(np.asarray(jax.device_get(pop), dtype=np.float64))
            y = score(torch.from_numpy(np.stack(points)))
            # The next group starts from a new key, mean and optimizer state.
            if gen + 1 == generations:
                break
            lanes = []
            for values, (key, tell, pop, state) in zip(y.numpy(), pending):
                fitness = jax.device_put(np.array(values, dtype=np.float32, copy=True), rt.device)
                state, _ = algo.tell(tell, pop, fitness, state, params)
                lanes.append((key, state))


def propose(method: str, seeds: list[int], budget: int, score: Score,
            pom_device: str, evotf_device: str) -> None:
    if method in {"pom", "metadistill_pom"}:
        run_pom(method, seeds, (budget+99)//100, score, pom_device)
    elif method == "lde":
        run_lde(seeds, (budget+199)//200, score)
    elif method == "evotf":
        run_evotf(seeds, (budget+99)//100, score, evotf_device)
    elif method in {"rlepso", "gleet"}:
        from .swarm import run_swarm
        run_swarm(method, seeds, budget, score)
    else:
        raise ValueError(method)
