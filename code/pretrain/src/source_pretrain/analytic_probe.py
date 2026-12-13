"""Frozen transfer diagnostics outside V10's 4K catalog, never training data.

These named analytical functions are small diagnostics, not official BBOB tests.
All arms use the same shared V10 teacher, initial populations and trajectories.
"""
from types import SimpleNamespace
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def probe_seed(uid, dimension):
    return 20261026 + abs(uid) * 1000 + dimension


def initial_population(uid, dimension):
    rng = np.random.default_rng(probe_seed(uid, dimension))
    return rng.uniform(-1, 1, (100, dimension)).astype(np.float32)


class AnalyticSuite:
    @staticmethod
    def get_problem(uid, dimension, instance=1):
        if uid not in (-1, -2, -3) or instance != 1:
            raise ValueError("Unknown diagnostic problem")
        d = dimension
        rng = np.random.default_rng(20261026 + d)
        rotation = np.linalg.qr(rng.standard_normal((d, d)))[0]
        shift = rng.uniform(-0.25, 0.25, d)
        class Problem:
            bounds = SimpleNamespace(lb=np.full(d, -1.), ub=np.full(d, 1.))
            def __call__(self, x):
                z = (np.asarray(x, np.float64) - shift) @ rotation
                if uid == -1:
                    return np.square(z).sum(-1)
                if uid == -2:
                    return (np.square(z) * np.logspace(0, 4, d)).sum(-1)
                z = 5.12 * z
                return (np.square(z) - 10 * np.cos(2 * np.pi * z) + 10).sum(-1)
        return Problem()


def prepare(project):
    project = Path(project)
    target = project / "inputs/analytic_probe"
    manifest = target / "manifest.json"
    if manifest.exists():
        value = json.loads(manifest.read_text())
        if any(r.get("storage_member") is None for r in value["runs"]):
            for r in value["runs"]:r["storage_member"] = ""
            manifest.write_text(json.dumps(value, indent=2) + "\n")
        return manifest
    target.mkdir(parents=True, exist_ok=True)
    path = project / "inputs/v10_teacher_core.py"
    spec = importlib.util.spec_from_file_location("_v10_probe_teacher", path)
    core = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = core
    spec.loader.exec_module(core)
    recipe = core.Recipe(**json.loads((project / "inputs/shared_recipe.json").read_text())["recipe"])
    runs = []
    for uid in (-1, -2, -3):
        for d in range(10, 101, 10):
            objective = AnalyticSuite.get_problem(uid, d)
            seed = probe_seed(uid, d)
            x = initial_population(uid, d)
            y = objective(x)
            teacher = core.Teacher(recipe, seed ^ 0xABC123)
            teacher.reset(x, y)
            states, fitness = [x.copy()], [y.copy()]
            delta, accepted = [], []
            for _ in range(99):
                parent = teacher.x.copy()
                z = teacher.ask()
                delta.append((z.astype(np.float64) - parent.astype(np.float64)).astype(np.float32))
                accepted.append(teacher.tell(objective(z)))
                states.append(teacher.x.copy())
                fitness.append(teacher.y.copy())
            filename = target / f"analytic_{abs(uid)}_d{d}.npz"
            np.savez_compressed(filename, populations=np.stack(states), fitnesses=np.stack(fitness),
                                transition_delta=np.stack(delta), moved=np.stack(accepted))
            runs.append(dict(path=str(filename), function_id=uid, instance_id=1, repeat_id=0,
                             dim=d, population_size=100, generations=99,
                             teacher_name="v10_gaussian", storage_member=""))
    value = dict(format="bbob_history_manifest_v2_multi_teacher", split="validation",
                 history_length=1, num_runs=len(runs), num_windows=99*len(runs),
                 population_size=100, teacher_names=["v10_gaussian"], runs=runs)
    manifest.write_text(json.dumps(value, indent=2) + "\n")
    return manifest
