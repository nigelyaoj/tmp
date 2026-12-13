"""Process-local simulator entry points. Never import PyTorch or start JAX on a DMC worker."""
import importlib
import os
from pathlib import Path
import sys
from tempfile import gettempdir

import numpy as np


def install_paths(assets):
    folder = Path(assets) / "sources/workstation/lowdim_recovery_20261121/control18/code"
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    spec = importlib.import_module("control_spec")
    if Path(spec.__file__).resolve().parent != folder.resolve():
        raise RuntimeError("Wrong control task definitions loaded")
    return spec


def initialize(assets, index):
    global task, engine, simulator
    spec = install_paths(assets)
    task = spec.TASKS[index]
    os.environ.setdefault("MUJOCO_GL", "disable")
    if task.backend == "dmc":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        os.environ["JAX_PLATFORMS"] = "cuda"
    spec.OUT = Path(os.environ.get("OFM_CONTROL_CACHE", Path(gettempdir()) / ("ofm-control-" + str(os.getuid()))))
    simulator = importlib.import_module("simulators")
    if task.backend == "brax":
        existing = os.environ.get("XLA_FLAGS", "").split()
        for flag in simulator.DETERMINISTIC_XLA.split():
            if flag not in existing:
                existing.append(flag)
        os.environ["XLA_FLAGS"] = " ".join(existing)
        # NativeAnt's three-lane executable has its own interpreter and uses
        # upstream reductions, including for each separate held-out policy.
        cls = importlib.import_module("ant_service").NativeAnt if task.name == "ant" else simulator.BraxEnv
        engine = cls(task)
    else:
        engine = simulator.dmc_env(task.index)


def episodes(job):
    points, seeds = job
    if task.backend == "brax":
        data, _physical_steps = engine.evaluate(points, seeds)
        return data
    return np.asarray([[engine.episode(row, seed) for seed in seeds] for row in points], np.float64)


def control_python(prefix):
    explicit = os.environ.get("OFM_CONTROL_PYTHON")
    sibling = Path(prefix).parent / "control"
    # The offline runtime uses one already validated interpreter and overlay.
    if not explicit and (Path(prefix).name != "venv" or not sibling.is_dir()):
        return None
    python = Path(explicit).absolute() if explicit else sibling / "bin/python"
    if not python.is_file() or not os.access(python, os.X_OK):
        raise RuntimeError(f"Control simulator interpreter does not exist or is not executable: {python}")
    return python


class SimulatorProcess:
    """The online runtime keeps JAX and Torch's incompatible CUDA wheels in separate venvs."""

    def __init__(self, python, assets, task_index, workers):
        import multiprocessing
        import subprocess
        parent, child = multiprocessing.Pipe(duplex=True)
        env = os.environ.copy()
        # Preserve Slurm's GPU visibility, CPU binding, and caches. Let JAX
        # resolve its own pip-provided libraries. A site with a driver shim can
        # supply the shim directory explicitly.
        for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "LD_LIBRARY_PATH", "LD_PRELOAD"):
            env.pop(name, None)
        env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", os.defpath)
        env["VIRTUAL_ENV"] = str(python.parent.parent)
        if os.environ.get("OFM_CONTROL_LD_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = os.environ["OFM_CONTROL_LD_LIBRARY_PATH"]
        args = [str(python), "-I", str(Path(__file__).resolve()), str(child.fileno()),
                str(assets), str(task_index), str(workers)]
        try:
            self.process = subprocess.Popen(args, pass_fds=(child.fileno(),), env=env)
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.connection = parent
        try:
            self._receive()
        except BaseException:
            self.shutdown()
            raise

    def _receive(self):
        try:
            ok, payload = self.connection.recv()
        except (EOFError, ConnectionResetError) as exc:
            raise RuntimeError(f"Control simulator exited unexpectedly (status {self.process.poll()})") from exc
        if not ok:
            raise RuntimeError(f"Control simulator failed:\n{payload}")
        return payload

    def map(self, func, jobs):
        if func is not episodes:
            raise ValueError("Simulator accepts episode jobs only")
        try:
            self.connection.send([(_pack(points), [int(seed) for seed in seeds]) for points, seeds in jobs])
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise RuntimeError(f"Control simulator exited unexpectedly (status {self.process.poll()})") from exc
        return [_unpack(item) for item in self._receive()]

    def shutdown(self):
        # EOF tells the peer to stop its worker pool, including after a failed job.
        self.connection.close()
        self.process.wait()


def _pack(values):
    # Send only built-in types through the private pipe; NumPy's pickle format
    # can change across the two environments.
    array = np.ascontiguousarray(values, dtype=np.float64)
    return array.shape, array.tobytes()


def _unpack(payload):
    shape, raw = payload
    return np.frombuffer(raw, dtype=np.float64).reshape(shape)


def _serve(fd, assets, index, workers):
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import ExitStack
    import multiprocessing
    from multiprocessing.connection import Connection
    import traceback
    with Connection(fd) as peer, ExitStack() as resources:
        try:
            if workers == 1:
                initialize(assets, index)
                run = map
            else:
                pool = resources.enter_context(ProcessPoolExecutor(
                    max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                    initializer=initialize, initargs=(assets, index)))
                run = pool.map
            peer.send((True, None))
            while True:
                requests = peer.recv()
                jobs = [(_unpack(item), seeds) for item, seeds in requests]
                peer.send((True, [_pack(a) for a in run(episodes, jobs)]))
        except (EOFError, BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            peer.send((False, traceback.format_exc()))


if __name__ == "__main__":
    _serve(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
