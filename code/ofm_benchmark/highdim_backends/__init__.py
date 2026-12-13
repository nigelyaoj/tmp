"""Load the archived high-dimensional objectives from a separately staged asset tree."""

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@lru_cache(maxsize=None)
def load_file(path):
    name = "_ofm_assets_" + hashlib.sha256(str(path).encode()).hexdigest()[:20]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=None)
def build_cuda(vendor, arch, nvcc):
    # Cache compiled artifacts separately from the (often read-only) asset bundle.
    # SM80 is A800; the same script can also compile for a local A6000.
    gpu = vendor / "gpu"
    native = vendor / "random_am_portable/benchmark/native"
    gpu_files = ("accel.hpp", "rotation_cache.hpp", "kernels.cu", "cec2013.cu", "build_bbob.py", "evaluator.py")
    key = hashlib.sha256(str(arch).encode())
    for tool in (nvcc, "g++"):
        key.update(subprocess.check_output([tool, "--version"]))
    for path in [*(gpu / f for f in gpu_files), *sorted(p for p in native.rglob("*") if p.is_file())]:
        key.update(path.name.encode() + b"\0" + path.read_bytes())
    cache = Path(os.environ.get("OFM_NATIVE_CACHE", Path.home() / ".cache/ofm_native"))
    cache.mkdir(parents=True, exist_ok=True)
    build = cache / key.hexdigest()
    with (cache / (build.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not build.exists():
            with tempfile.TemporaryDirectory(dir=cache) as staging:
                tree = Path(staging) / "payload"
                dst = tree / "gpu"
                (dst / "build").mkdir(parents=True)
                for name in gpu_files:
                    shutil.copyfile(gpu / name, dst / name)
                shutil.copytree(native, tree / "sources/bbob_native/native")
                subprocess.run([nvcc, "-std=c++17", "-O3", f"-arch=sm_{arch}",
                                "--fmad=false", "--prec-div=true", "--prec-sqrt=true",
                                "--ftz=false", "-Xcompiler=-fPIC", "--shared", "kernels.cu",
                                "-o", "build/libsoea_cuda.so"], cwd=dst, check=True)
                subprocess.run([sys.executable, "build_bbob.py"], cwd=dst, check=True)
                tree.rename(build)
    return load_file(build / "gpu/evaluator.py")


@lru_cache(maxsize=1)
def references():
    return json.loads(Path(__file__).with_name("qualifications.json").read_text())


def verify_points(problem, fid, dim):
    expected = references()[f"{dim}:{fid}"]
    x = np.random.default_rng(20261108 + dim * 100 + fid).uniform(-5., 5., (100, dim))
    x[0], x[1], x[2], x[3] = 0., -5., 5., problem.xopt
    if digest(x) != expected["points"]:
        raise ValueError("Archived BBOB probe coordinates/optimum differ")
    if digest(problem.eval_many(x)) != expected["values"]:
        raise ValueError("BBOB score differs from archived FP64 CPU probe")
    problem.reset()  # The separate 100 qualification probes are outside all case FE ledgers.


@contextmanager
def objective(assets, suite, fid, instance, dim, device):
    vendor = Path(assets).resolve() / "experiments/highdim_gpu/vendor"
    portable = vendor / "random_am_portable"
    if suite == "cec2013-lsgo":
        # cec_problem.py imports its adjacent cec_reference package.
        sys.path.insert(0, str(portable))
        try:
            cls = load_file(portable / "cec_problem.py").CECProblem
        finally:
            sys.path.remove(str(portable))
        with cls(fid, instance, dim) as problem:
            yield problem, "cec2013_reference_cpu"
        return
    if suite != "bbob" or instance != 1:
        raise ValueError(f"Unsupported high-dimensional case: {suite}/{instance}")

    mode = os.environ.get("OFM_HIGH_BBOB", "auto")
    if mode not in ("auto", "cpu", "cuda"):
        raise ValueError("OFM_HIGH_BBOB must be auto, cpu or cuda")
    problem = None
    nvcc = shutil.which("nvcc")
    # The full reference archive already contains locally built libraries. The
    # transfer bundle includes sources only and compiles for the target card.
    gpu_dir = vendor / "gpu"
    prebuilt = all((gpu_dir / "build" / f).is_file()
                   for f in ("libsoea_cuda.so", "bbob/libbbob_gpu.so"))
    if mode != "cpu" and device.type == "cuda" and (nvcc or prebuilt):
        try:
            import torch
            major, minor = torch.cuda.get_device_capability(device)
            engine = (build_cuda(vendor, 10 * major + minor, nvcc) if nvcc
                      else load_file(gpu_dir / "evaluator.py"))
            cache = Path(os.environ.get("OFM_NATIVE_CACHE", Path.home() / ".cache/ofm_native"))
            os.environ.setdefault("SOEA_ROTATION_CACHE", str(cache / "rotations"))
            index = torch.cuda.current_device() if device.index is None else device.index
            problem = engine.BBOB(fid, dim, instance, index, "cuda")
            verify_points(problem, fid, dim)
            backend = "bbob_qualified_fp64_cuda" if problem.gpu is not None else "bbob_qualified_exact_cpu"
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
            if problem is not None:
                problem.close()
                problem = None
            if mode == "cuda":
                raise
            warnings.warn(f"Using reference BBOB D{dim}/F{fid} after accelerator error: {error}")
    elif mode == "cuda":
        raise RuntimeError("OFM_HIGH_BBOB=cuda requires CUDA and nvcc or compatible archived libraries")
    if problem is None:
        problem = load_file(portable / "benchmark/bbob.py").BBOBProblem(fid, instance, dim)
        backend = "bbob_reference_cpu"
    try:
        yield problem, backend
    finally:
        problem.close()
