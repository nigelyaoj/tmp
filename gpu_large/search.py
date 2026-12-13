"""Batched CCGA with populations, proposals, scores and selection resident on CUDA."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Callable, Protocol, TypeVar

import numpy as np
import torch

from causal_population.precision import configure_precision
from ofm_benchmark.highdim_reference import balanced_groups
from ofm_benchmark.highdim_backends import digest

ResultT = TypeVar("ResultT")

class Scorer(Protocol):
    evaluations: int
    optimum: float

    def __call__(self, points: torch.Tensor) -> torch.Tensor: ...

    def prepare_group(self, context: torch.Tensor, group: torch.Tensor) -> None: ...


@dataclass(frozen=True)
class RandomPlan:
    initial: torch.Tensor  # [repeats, population=100, dimension], FP64
    groups: torch.Tensor  # [group visits, repeats, group width=100], int64
    noise: torch.Tensor  # [model calls, repeats, population=100, width=100], FP64
    initial_hashes: tuple[str, ...]
    budget: int
    dimension: int


def prepare_random_plan(cases: list[dict], device: torch.device) -> RandomPlan:
    if not cases:
        raise ValueError("At least one archived case is required")
    dimension, budget = int(cases[0]["dimension"]), int(cases[0]["budget"])
    if dimension < 100 or dimension % 100 or budget < 100 or budget % 100:
        raise ValueError("Expected a supported BBOB dimension and complete N100 populations")
    if any(int(c["dimension"]) != dimension or int(c["budget"]) != budget for c in cases):
        raise ValueError("A resident batch requires equal dimensions and budgets")
    repeats, calls = len(cases), (budget-100)//200
    visits = (budget-100+199)//200
    required = repeats * (100 * dimension + calls * 100 * 100 + visits * 100) * 8
    # Release unused initialization/qualification blocks before asking the
    # driver for free memory. Its free count excludes PyTorch's reusable cache.
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info(device)
    # Model and matrices are already allocated. Reserve space for live full
    # populations, active matrix rows, objective tiles and model activations.
    workspace = 4 * 2**30 + repeats * 100 * dimension * 8 * 4
    if required + workspace > free_bytes:
        raise MemoryError(f"Random plan needs {required / 2**30:.2f} GiB plus "
                          f"{workspace / 2**30:.2f} GiB workspace; "
                          f"only {free_bytes / 2**30:.2f} GiB is free")
    initial = np.empty((repeats,100,dimension),dtype=np.float64)
    groups = np.empty((visits,repeats,100),dtype=np.int64)
    # Keep the complete noise plan on CUDA while bounding host staging memory.
    # Eight concurrent D10000 workers must not each allocate an 8 GB host copy.
    noise_gpu = torch.empty((calls,repeats,100,100),dtype=torch.float64,device=device)
    lower, upper = np.full(dimension,-5.), np.full(dimension,5.)
    count = dimension//100
    for repeat,case in enumerate(cases):
        seed = int(case["seed"])
        initial[repeat] = np.random.default_rng(seed).uniform(lower,upper,size=(100,dimension))
        rng = np.random.default_rng(seed ^ 0xA2F15EED)
        for start in range(0,visits,count):
            partition = balanced_groups(dimension,rng)
            for offset,group in enumerate(partition[:visits-start]):
                groups[start+offset,repeat] = group
    for start in range(0,calls,32):
        count_in_chunk = min(32,calls-start)
        noise_chunk = np.empty((count_in_chunk,repeats,100,100),dtype=np.float64)
        for repeat,case in enumerate(cases):
            seed = int(case["seed"])
            for offset in range(count_in_chunk):
                call = start + offset
                noise_chunk[offset,repeat] = np.random.default_rng(seed+104729*(call+1)).standard_normal((100,100))
        noise_gpu[start:start+count_in_chunk].copy_(torch.from_numpy(noise_chunk))
    hashes = tuple(digest(x) for x in initial)
    return RandomPlan(torch.as_tensor(initial,device=device),torch.as_tensor(groups,device=device),
                      noise_gpu,hashes,budget,dimension)


class GPUPolicy:
    def __init__(self, model: torch.nn.Module, repeats: int):
        if model.config.model_dim != 100 or model.config.population_size != 100 or model.training:
            raise ValueError("Expected an evaluation-mode N100/D100 OFM policy")
        self.model = model
        device = next(model.parameters()).device
        self.dims = torch.full((repeats,),100,dtype=torch.long,device=device)

    def __call__(self, parent: torch.Tensor, fitness: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        normalized = (2*(parent+5.)/10.-1.).clamp(-1,1).float()
        result = self.model(normalized[:,None],fitness[:,None],self.dims,
                            use_cache=False,collect_moe_stats=False)
        mu, logvar, scale = (result[k][:,0].double()
                            for k in ("relative_mean","relative_log_var","delta_scale"))
        parent64 = normalized.double()
        raw = parent64+scale[:,None]*(mu+torch.exp(.5*logvar)*noise)
        repaired = torch.where(raw < -1,(parent64-1)*.5,
                               torch.where(raw > 1,(parent64+1)*.5,raw))
        repaired = repaired.clamp(-1,1).float().double()
        return (-5.+(repaired+1.)*10./2.).clamp(-5,5)


@dataclass
class StageTimes:
    pairs: dict[str,list[tuple[torch.cuda.Event,torch.cuda.Event]]] = field(default_factory=dict)

    def measure(self, name: str, action: Callable[[],ResultT]) -> ResultT:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = action()
        end.record()
        self.pairs.setdefault(name,[]).append((start,end))
        return result

    def seconds(self) -> dict[str,float]:
        return {name:sum(a.elapsed_time(b) for a,b in pairs)/1000 for name,pairs in self.pairs.items()}


@dataclass
class SearchResult:
    rows: list[dict]
    winners: np.ndarray
    elapsed_seconds: float
    stage_seconds: dict[str,float]


def run_search(cases: list[dict], plan: RandomPlan, objective: Scorer,
               proposer: Callable[[torch.Tensor,torch.Tensor,torch.Tensor],torch.Tensor], *,
               amp_dtype: str = "bf16", trace: Callable | None = None,
               progress: Callable[[dict],None] | None = None) -> SearchResult:
    """Run independent repeats together; only diagnostics/final artifacts leave CUDA."""
    configure_precision(amp_dtype)
    device = plan.initial.device
    repeats, population, dimension = plan.initial.shape
    if len(cases) != repeats or population != 100:
        raise ValueError("Cases and random plan disagree")
    ids = torch.arange(repeats,device=device)
    stages = StageTimes()
    physical_start = objective.evaluations
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device.type,dtype=torch.bfloat16,
                                                enabled=amp_dtype == "bf16"):
        storage = plan.initial.clone()
        finite = torch.ones((),dtype=torch.bool,device=device)

        def score(points: torch.Tensor, visit: int, kind: str) -> torch.Tensor:
            nonlocal finite
            values = stages.measure("objective",lambda:objective(points.reshape(-1,dimension))).reshape(repeats,100)
            finite = finite & torch.isfinite(values).all()
            if trace is not None:
                trace(visit,kind,points,values)
            return values

        y = score(storage,-1,"initial")
        initial_y = y.cpu().numpy()  # One initial artifact, outside the visit loop.
        best = y.min(dim=1).values
        context = storage[ids,y.argmin(dim=1)].clone()
        for visit in range(len(plan.groups)):
            group = plan.groups[visit]
            stages.measure("rotation_setup", lambda: objective.prepare_group(context, group))
            coordinates = group[:,None,:].expand(repeats,100,100)
            parent = storage.gather(2,coordinates)
            full = context[:,None,:].expand(repeats,100,dimension).clone()
            full.scatter_(2,coordinates,parent)
            parent_y = score(full,visit,"parent")
            values, vectors = parent_y,parent
            if visit < len(plan.noise):
                child = stages.measure("proposal",lambda:proposer(parent,parent_y,plan.noise[visit]))
                if child.shape != parent.shape or child.dtype != torch.float64 or child.device != device:
                    raise ValueError("Expected a native-domain FP64 CUDA proposal [repeats,100,100]")
                finite = finite & torch.isfinite(child).all() & (child>=-5).all() & (child<=5).all()
                full.scatter_(2,coordinates,child)
                child_y = score(full,visit,"child")
                values = torch.cat((parent_y,child_y),dim=1)
                vectors = torch.cat((parent,child),dim=1)
                survivors = torch.argsort(values,dim=1,stable=True)[:,:100]
                selected = vectors.gather(1,survivors[:,:,None].expand(repeats,100,100))
                storage.scatter_(2,coordinates,selected)
            winner = values.argmin(dim=1)
            candidate = values[ids,winner]
            improved = candidate < best
            update = torch.where(improved[:,None],vectors[ids,winner],context.gather(1,group))
            context.scatter_(1,group,update)
            best = torch.minimum(best,candidate)
            if progress is not None and ((visit+1)%50 == 0 or visit+1 == len(plan.groups)):
                torch.cuda.synchronize(device)
                progress(dict(visits=visit+1,total_visits=len(plan.groups),
                              elapsed_seconds=time.perf_counter()-started))
        if not bool(finite):
            raise FloatingPointError("Nonfinite scores or invalid proposals occurred during GPU search")
        final_best = best.cpu().numpy()
        winners = context.cpu().numpy()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter()-started
    if objective.evaluations-physical_start != plan.budget*repeats:
        raise RuntimeError("GPU physical and algorithm FE ledgers disagree")
    rows = [dict(FE=plan.budget,best_raw=float(final_best[i]),initial_fe=100,
                 parent_fe=100*len(plan.groups),child_fe=100*len(plan.noise),
                 model_calls=len(plan.noise),cycles=math.ceil(len(plan.groups)/(dimension//100)),
                 initial_sha256=plan.initial_hashes[i],initial_fitness_sha256=digest(initial_y[i]),
                 optimum=objective.optimum,objective_backend="bbob_fp64_gpu_incremental")
            for i in range(repeats)]
    return SearchResult(rows,winners,elapsed,stages.seconds())
