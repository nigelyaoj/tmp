"""All candidates are evaluated through the shared high-dimensional FE guard."""
from __future__ import annotations
import math
import os
import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


class Unsupported(ValueError):
    """The released method cannot run this configuration."""


LEGACY = Path(os.environ.get('HD_LEGACY_ROOT', '/data/yichenli/metabbo_benchmark_v2_20261106'))
MD = {'les_md_baseline','lga_md_baseline','lde_md_baseline','pom_md_baseline',
      'metadistill_les','metadistill_lde','metadistill_lga','metadistill_pom'}
LLM = {'eoh_continue_deepseek','reevo_continue_deepseek','meoh_continue_deepseek'}


class LegacyProblem:
    """Adapt raw NumPy/Torch proposals to the single authoritative FE counter."""
    differentiable_objective = None
    optimum = None
    metadata = {}

    def __init__(self, problem, budget):
        self.source = problem
        self.dim = self.dimension = int(problem.dim)
        self.budget = int(budget)
        self.best_raw = np.inf
        self.evaluations = 0
        self.lb, self.ub = problem.lb, problem.ub
        # MetaBox PSO accepts scalar bounds for uniform boxes.
        lo, hi = np.asarray(self.lb), np.asarray(self.ub)
        if np.all(lo == lo.flat[0]) and np.all(hi == hi.flat[0]):
            self.lb, self.ub = float(lo.flat[0]), float(hi.flat[0])
        self.lower_bounds = np.broadcast_to(self.lb, (self.dim,))
        self.upper_bounds = np.broadcast_to(self.ub, (self.dim,))
        self.name = getattr(problem, 'name', 'highdim')

    def remaining(self):
        return self.budget - self.evaluations

    def eval(self, x):
        tensor = x if hasattr(x, 'detach') else None
        if tensor is not None:
            x = tensor.detach().cpu().numpy()
        x = np.asarray(x, dtype=np.float64)
        rows = x.reshape(-1, self.dim)
        values = np.asarray(self.source.eval(rows), dtype=np.float64).reshape(-1)
        self.evaluations += len(values)
        if len(values):
            self.best_raw = min(self.best_raw, float(values.min()))
        result = float(values[0]) if x.ndim == 1 else values.reshape(x.shape[:-1])
        if tensor is not None:
            return tensor.new_tensor(result)
        return result

    eval_many = func = __call__ = eval

    def reset(self):
        if self.evaluations:
            raise RuntimeError('The objective cannot be reset after initialization')


def run(method, problem, seed, budget):
    if method in {'rldas','rnnopt','b2opt'} and problem.dim != 10:
        raise Unsupported(f'{method}: released checkpoint is fixed to D10')
    if method == 'rldeafl' and problem.dim > 512:
        raise Unsupported('rldeafl: released checkpoint uses a 512-coordinate positional encoding')
    if str(LEGACY/'src') not in sys.path:
        sys.path.insert(0,str(LEGACY/'src'))
    obj = LegacyProblem(problem,budget)
    if method in {'slpso_gs','rmpso','lsmde','ptlso','edg','cbcco'}:
        from .large_scale import run_large_scale
        return run_large_scale(method,obj,seed,budget)
    import torch
    from metabbo_benchmark.algorithms import ALGORITHMS, checkpoint_path, load_agent, load_optimizer
    from metabbo_benchmark.config import load_config
    if method not in ALGORITHMS:
        raise Unsupported(f'Unknown released method: {method}')
    spec = ALGORITHMS[method]
    device = os.getenv('HD_MODEL_DEVICE','cpu')
    if device not in {'cpu','cuda:0'}:
        raise ValueError(f'Unsupported inference device {device}')
    if device != 'cpu' and method not in MD | {'a2m_continue_v2','evotf'}:
        raise Unsupported(f'{method} release adapter uses CPU')
    config = replace(load_config(LEGACY/'configs/continuous_v2.toml'), device=device,
                     budget=budget, default_generations=budget)
    pop = spec.population_size or 100
    # Some legacy population rollouts stop at floor(B/N). The outer guard
    # charges the true remaining prefix of the next native population.
    launch_budget = math.ceil(budget/pop)*pop
    torch.set_default_dtype(torch.float64)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if method in MD:
        from metabbo_benchmark.metadistill_runner import run_metadistill
        run_metadistill(problem=obj,spec=spec,checkpoint=checkpoint_path(spec,config),
                        seed=seed,budget=launch_budget,generation_cap=budget,requested_device=device)
    elif method in LLM:
        from metabbo_benchmark.llm_heuristics import RUNNERS
        RUNNERS[method](100,budget,_LanguageModelProblem(obj),seed=seed,
                        rng=np.random.default_rng(seed))
    elif method in {'gtde150','sdmspso'}:
        from metabbo_benchmark.traditional_runner import run_traditional
        run_traditional(problem=obj,algorithm=method,seed=seed,budget=budget)
    elif method == 'a2m_continue_v2':
        from metabbo_benchmark.a2m_ablation_runner import run_a2m_ablation
        run_a2m_ablation(problem=obj,checkpoint=checkpoint_path(spec,config),algorithm=method,
                         seed=seed,budget=launch_budget,generation_cap=budget,requested_device=device)
    elif method == 'evotf':
        from metabbo_benchmark.evotf_runner import run_evotf
        run_evotf(problem=obj,checkpoint=checkpoint_path(spec,config),population_size=pop,seed=seed,
                  budget=launch_budget,generation_cap=budget,requested_device=device)
    elif method in {'rlepso','rldeafl','gleet'}:
        from metabbo_benchmark.runner import CappedEnvironment
        agent = load_agent(spec,config,obj.dim)
        optimizer = load_optimizer(spec,config,obj.dim,'bbob')
        env = CappedEnvironment(obj,optimizer,budget,spec.generation_mode)
        with torch.no_grad():
            agent.rollout_episode(env,seed,{})
    elif method in {'abom','designx'}:
        if method == 'designx':
            from .designx import run_designx
            run_designx(obj,seed,100,LEGACY/'vendor/designx')
        else:
            from metabbo_benchmark.external_baselines import run_abom
            run_abom(obj,seed,100,LEGACY/'vendor/abom')
    else:
        raise Unsupported(f'No evaluation adapter for {method}')
    if obj.evaluations != budget:
        raise RuntimeError(f'{method}: {obj.evaluations}/{budget} evaluations')
    return {'execution_device':device, 'real_fe':obj.evaluations, 'best_raw':obj.best_raw}


class _LanguageModelProblem:
    def __init__(self, objective):
        self.dimension = objective.dim
        self.lower_bound = objective.lower_bounds
        self.upper_bound = objective.upper_bounds
        self.evaluate = objective.eval
