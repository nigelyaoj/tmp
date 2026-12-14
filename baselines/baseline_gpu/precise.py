"""Keep the CPU arithmetic and shape used by the released policies on sensitive cases."""
from __future__ import annotations

from copy import copy
from functools import lru_cache
import numpy as np
import torch

from .policies import Score, configure_device, initial, model, repair


def needs_native(method: str, function: int) -> bool:
    return (method in {"pom", "metadistill_pom"} and function in {19, 23}
            or method == "pom" and function == 16
            or method == "lde" and function == 19)


@lru_cache(maxsize=1)
def native_problem(function: int, dimension: int):
    import ioh
    return ioh.get_problem(function, instance=1, dimension=dimension, problem_class=ioh.ProblemClass.BBOB)


class Capture:
    useRepaire = True
    fun = {"xlb": -5., "xub": 5.}
    repaire = staticmethod(repair)

    def calfitness(self, x: torch.Tensor):
        self.x = repair(x)
        # Selection is performed after all lanes receive their real scores.
        raise ProposalReady


class ProposalReady(Exception):
    pass


def native_proposals(method: str, seeds: list[int], budget: int, score: Score) -> None:
    """Share frozen weights, retaining the CPU B=1 network and RNG per repeat."""
    configure_device("cpu")
    net = model(method, "cpu")
    n = net.popsize
    x = initial(seeds, n)
    y = score(x)
    lanes = []
    for seed in seeds:
        lane = copy(net)
        rng = torch.Generator().manual_seed(seed)
        if method == "lde":
            lane._rng = torch.Generator()
            lane.seed = seed
            lane.reset()
            torch.rand((sum(p.numel() for p in lane.controller.parameters()),), generator=rng, dtype=torch.float64)
        lanes.append((lane, rng.get_state()))
    for _ in range(n, budget, n):
        next_lanes, trials = [], []
        for i, (lane, state) in enumerate(lanes):
            capture = Capture()
            population = torch.cat((y[i, :, None], x[i]), dim=-1)[None]
            torch.set_rng_state(state)
            try:
                lane(population, capture)
            except ProposalReady:
                trials.append(capture.x[0])
            else:
                raise RuntimeError("Expected one native population request")
            next_lanes.append((lane, torch.get_rng_state()))
        lanes = next_lanes
        trial = torch.stack(trials)
        values = score(trial)
        if method == "lde":
            for i, (lane, _) in enumerate(lanes):
                h, _ = lane._make_U_t(y[i])
                lane._histories.append(h)
        else:
            indices = y.argsort(dim=1)
            y = y.gather(1, indices)
            x = x.gather(1, indices[..., None].expand_as(x))
        better = values < y
        x = torch.where(better[..., None], trial, x)
        y = torch.where(better, values, y)
