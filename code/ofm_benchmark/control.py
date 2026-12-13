"""Control18 with 3 search episodes per FE and 100 held-out test seeds per winner."""
import atexit
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import sys
from pathlib import Path
import time

import numpy as np

from . import control_sim
from .lowdim import rollout


# Retain compiled JAX code and MuJoCo environments across repeat/checkpoint
# batches within a task. Release the previous task's GPU context when switching.
_pool = None
_pool_key = None


def close():
    global _pool, _pool_key
    if _pool is not None:
        _pool.shutdown()
    _pool = _pool_key = None


atexit.register(close)


def _engine(assets, task, workers):
    global _pool, _pool_key
    control_python = control_sim.control_python(sys.prefix)
    key = (assets, task.index, workers, control_python)
    if key != _pool_key:
        close()
        if control_python:
            _pool = control_sim.SimulatorProcess(control_python, assets, task.index, workers)
        else:
            _pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                        initializer=control_sim.initialize, initargs=(assets, task.index))
        _pool_key = key
    return _pool


def evaluate(model, cases, *, assets, cpus):
    if not cases:
        return []
    assets = Path(assets).resolve()
    task_id = cases[0]["problem_id"]
    tasks = control_sim.install_paths(assets).TASKS
    task = next((t for t in tasks if t.id == task_id), None)
    if task is None:
        raise ValueError(f"Unknown control task {task_id}")
    for c in cases:
        expected_seed = 20260609 + 100000 * (task.index + 1) + c["repeat"]
        if (c["problem_id"], c["suite"], c["dimension"], c["budget"], c["seed"]) != (
                task.id, task.backend, task.dim, 2000, expected_seed):
            raise ValueError(f"Control case disagrees with archived protocol: {c}")
    workers = max(1, cpus - 1) if task.backend == "dmc" else 1
    engine = _engine(assets, task, workers)
    seeds = task.seeds()
    test_seeds = task.seeds(True)

    def returns(jobs, test=False):
        if task.backend == "dmc" and test:
            return np.concatenate(list(engine.map(control_sim.episodes, jobs)), axis=1)
        return np.concatenate(list(engine.map(control_sim.episodes, jobs)), axis=0)

    def search(points):
        lanes, pop, dim = points.shape
        flat = points.reshape(-1, dim)
        chunks = (np.array_split(flat, min(len(flat), workers * 3))
                  if task.backend == "dmc" else [flat])
        data = returns([(chunk, seeds) for chunk in chunks])
        if data.shape != (len(flat), 3, 3) or not np.isfinite(data).all():
            raise ValueError(f"Invalid search rollout for {task.id}")
        return -np.mean(data[:, :, 0], dtype=np.float64, axis=1).reshape(lanes, pop)

    start = time.monotonic()
    records, winners = rollout(model, cases, -5., 5., search)
    batch_seconds = time.monotonic() - start
    for row, winner in zip(records, winners):
        start = time.monotonic()
        # Single-policy hold-out requests preserve the original lane order,
        # including NativeAnt's non-divisible (100 seeds, 3 native lanes) tail.
        chunks = (np.array_split(test_seeds, min(len(test_seeds), workers * 3))
                  if task.backend == "dmc" else [test_seeds])
        data = returns([(winner[None], [int(s) for s in chunk]) for chunk in chunks], test=True)
        if data.shape != (1, 100, 3) or not np.isfinite(data).all():
            raise ValueError(f"Invalid held-out rollout for {task.id}")
        scores = data[0, :, 0]
        row.update(best_search_return=-row["best_raw"], mean_test_return=float(scores.mean()),
                   std_test_return=float(scores.std(ddof=1)), search_episodes=3 * row["FE"],
                   test_episodes=100, search_batch_seconds=batch_seconds, search_batch_lanes=len(cases),
                   test_seconds=time.monotonic() - start, optimum=None)
    return records
