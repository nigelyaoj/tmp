"""Cooperatively batch actual swarm requests, including RLEPSO restart calls."""
from __future__ import annotations

import ctypes
from dataclasses import replace
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
from types import MethodType

from greenlet import greenlet, getcurrent
import numpy as np
import torch

from . import METHODS
from .policies import ALGORITHMS, Score, config, load_optimizer, model


@lru_cache(None)
def neighbor_kernel():
    source = Path(__file__).with_name("fdr.cpp")
    build = Path(os.environ.get("OFM_NATIVE_CACHE", tempfile.gettempdir())) / "baseline_fdr"
    build.mkdir(parents=True, exist_ok=True)
    output = build / (hashlib.sha256(source.read_bytes()).hexdigest()[:16]+".so")
    if not output.is_file():
        with tempfile.TemporaryDirectory(dir=build) as tmp:
            target = Path(tmp)/output.name
            subprocess.run(["g++", "-std=c++17", "-fPIC", "-shared", "-O3", "-ffp-contract=off",
                            str(source), "-o", str(target)], check=True)
            target.replace(output)
    callback = ctypes.CDLL(str(output)).best_neighbor
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    callback.argtypes = [ctypes.c_int, ctypes.c_int, array, array, array]
    callback.restype = None
    return callback


def fdr(optimizer) -> np.ndarray:
    particles = optimizer._RLEPSO_Optimizer__particles
    pos = np.ascontiguousarray(particles["pbest_position"], dtype=np.float64)
    cost = np.ascontiguousarray(particles["pbest"], dtype=np.float64)
    if pos.shape != (100, 100) or cost.shape != (100,):
        raise ValueError("Expected 100 particles in a 100-dimensional group")
    target = np.empty_like(pos)
    neighbor_kernel()(100, 100, pos, cost, target)
    return optimizer.rng.rand(*pos.shape) * (target-pos)


class GroupEnd(Exception):
    pass


class PopulationRequest:
    dim = dimension = 100
    lb, ub = -5., 5.
    optimum = None

    def eval(self, rows):
        return getcurrent().parent.switch(np.asarray(rows, dtype=np.float64))


def run_swarm(method: str, seeds: list[int], budget: int, score: Score) -> None:
    agent = model(method, "cpu")
    cfg = replace(config(), budget=budget, default_generations=budget)
    spec = ALGORITHMS[METHODS[method]]

    def lane(seed: int) -> None:
        problem = PopulationRequest()
        optimizer = load_optimizer(spec, cfg, 100, "bbob")
        if method == "rlepso":
            optimizer._RLEPSO_Optimizer__get_v_fdr = MethodType(fdr, optimizer)
        optimizer.seed(seed)
        try:
            state = optimizer.init_population(problem)
            while True:
                action = agent.actor(torch.Tensor(state).unsqueeze(0))[0].detach().numpy()
                action = action[0] if method == "rlepso" else action.squeeze()
                state, *_ = optimizer.update(action, problem)
        except GroupEnd:
            return

    # Preserve the original per-lane PyTorch actor RNG while yielding each NumPy
    # swarm at its real evaluation site. Restart queries can occur in only some lanes.
    workers = [greenlet(lane) for _ in seeds]
    rng = [torch.Generator().manual_seed(seed).get_state() for seed in seeds]
    arguments = list(seeds)
    remaining = budget
    try:
        while remaining:
            requests = []
            for i, worker in enumerate(workers):
                torch.set_rng_state(rng[i])
                candidates = worker.switch(arguments[i])
                rng[i] = torch.get_rng_state()
                if worker.dead or candidates.shape != (100,100):
                    raise RuntimeError("Unexpected swarm termination or population size")
                requests.append(candidates)
            values = score(torch.from_numpy(np.stack(requests)))
            remaining -= min(remaining, 100)
            arguments = list(values.numpy())
    finally:
        for worker in workers:
            if not worker.dead:
                worker.throw(GroupEnd)
