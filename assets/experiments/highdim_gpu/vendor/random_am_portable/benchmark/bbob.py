"""Local noiseless BBOB F1-F24; numerical functions live in native/bbob/*.hpp.

This module does not import, install or fall back to IOH. The local C++ sources
are compiled once with ``python build.py`` and accessed through stdlib ctypes.
"""
from pathlib import Path
import ctypes
import hashlib
import importlib.util
import json
import operator
import threading
import weakref
from functools import lru_cache

import numpy as np

ROOT = Path(__file__).resolve().parent
FUNCTION_NAMES = (
    "Sphere", "Ellipsoid", "Rastrigin", "BuecheRastrigin", "LinearSlope",
    "AttractiveSector", "StepEllipsoid", "Rosenbrock", "RosenbrockRotated",
    "EllipsoidRotated", "Discus", "BentCigar", "SharpRidge", "DifferentPowers",
    "RastriginRotated", "Weierstrass", "Schaffers10", "Schaffers1000",
    "GriewankRosenbrock", "Schwefel", "Gallagher101", "Gallagher21", "Katsuura",
    "LunacekBiRastrigin",
)
_DOUBLE_PTR = ctypes.POINTER(ctypes.c_double)


@lru_cache(maxsize=1)
def _verified_backend():
    manifest = ROOT / "build/build.json"
    binary = ROOT / "build/libbbob_local.so"
    if not manifest.is_file() or not binary.is_file():
        raise RuntimeError(f"Local BBOB has not been built. Run: python {ROOT / 'build.py'}")
    data = json.loads(manifest.read_text())
    spec = importlib.util.spec_from_file_location("_local_bbob_build", ROOT / "build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    if data["source_sha256"] != build.source_digest():
        raise RuntimeError(f"Local BBOB source changed. Rebuild with: python {ROOT / 'build.py'}")
    if data["binary_sha256"] != hashlib.sha256(binary.read_bytes()).hexdigest():
        raise RuntimeError("Local BBOB binary does not match its build manifest")
    return data


def backend_metadata():
    """Return the verified implementation identity for experiment manifests."""
    return {**_verified_backend(), "root": str(ROOT)}


@lru_cache(maxsize=1)
def _library():
    _verified_backend()
    lib = ctypes.CDLL(str(ROOT / "build/libbbob_local.so"))
    lib.bbob_last_error.argtypes = []
    lib.bbob_last_error.restype = ctypes.c_char_p
    lib.bbob_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.bbob_create.restype = ctypes.c_void_p
    lib.bbob_destroy.argtypes = [ctypes.c_void_p]
    lib.bbob_destroy.restype = None
    lib.bbob_fopt.argtypes = [ctypes.c_void_p]
    lib.bbob_fopt.restype = ctypes.c_double
    lib.bbob_xopt.argtypes = [ctypes.c_void_p, _DOUBLE_PTR]
    lib.bbob_xopt.restype = None
    lib.bbob_evaluate.argtypes = [ctypes.c_void_p, _DOUBLE_PTR, ctypes.c_size_t, _DOUBLE_PTR]
    lib.bbob_evaluate.restype = ctypes.c_int
    return lib


class BBOBProblem:
    """Reusable local function with IOH-0.3.22-compatible instance generation.

    Args: function_id in 1..24; instance_id >= 1; dimension >= 2.
    Bounds are [-5, 5]; outside points receive the original function's penalty.
    ``optimum`` is the recorded fopt; ``xopt`` is the recorded optimum position.
    No objective evaluation is charged for retrieving either of them.
    """

    def __init__(self, function_id: int, instance_id: int, dimension: int):
        self.function_id = operator.index(function_id)
        self.instance_id = operator.index(instance_id)
        self.dimension = operator.index(dimension)
        if not 1 <= self.function_id <= 24:
            raise ValueError("function_id must be in 1..24")
        if not 1 <= self.instance_id <= 214648:
            raise ValueError("instance_id must be in 1..214648 (32-bit seed arithmetic)")
        if not 2 <= self.dimension <= 2147483647:
            raise ValueError("dimension must be in 2..2147483647")
        self._lib = _library()
        self._lock = threading.RLock()
        self._handle = self._lib.bbob_create(self.function_id, self.instance_id, self.dimension)
        if not self._handle:
            raise RuntimeError(self._lib.bbob_last_error().decode())
        self._finalizer = weakref.finalize(self, self._lib.bbob_destroy, self._handle)
        self._optimum = float(self._lib.bbob_fopt(self._handle))
        self._xopt = np.empty(self.dimension, dtype=np.float64)
        self._lib.bbob_xopt(self._handle, self._xopt.ctypes.data_as(_DOUBLE_PTR))
        self.lower_bounds = np.full(self.dimension, -5.0)
        self.upper_bounds = np.full(self.dimension, 5.0)
        self.name = FUNCTION_NAMES[self.function_id - 1]
        self.evaluations = 0

    @property
    def optimum(self):
        return self._optimum

    @property
    def xopt(self):
        return self._xopt.copy()

    def _check_open(self):
        if not self._finalizer.alive:
            raise RuntimeError("BBOB problem is closed")

    def __call__(self, x):
        point = np.asarray(x, dtype=np.float64)
        if point.shape != (self.dimension,):
            raise ValueError(f"Expected shape ({self.dimension},), received {point.shape}")
        return float(self.eval_many(point.reshape(1, self.dimension))[0])

    def eval_many(self, x):
        points = np.asarray(x, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != self.dimension:
            raise ValueError(f"Expected shape (n, {self.dimension}), received {points.shape}")
        points = np.require(points, dtype=np.float64, requirements=["C", "A"])
        result = np.empty(len(points), dtype=np.float64)
        with self._lock:
            self._check_open()
            status = self._lib.bbob_evaluate(self._handle, points.ctypes.data_as(_DOUBLE_PTR), len(points), result.ctypes.data_as(_DOUBLE_PTR))
            if status:
                raise RuntimeError(self._lib.bbob_last_error().decode())
            self.evaluations += int(np.isfinite(points).all(axis=1).sum())
        return result

    def reset(self):
        with self._lock:
            self._check_open()
            self.evaluations = 0

    def close(self):
        with self._lock:
            self._finalizer()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_):
        self.close()


def get_problem(fid: int, instance: int = 1, dimension: int = 10):
    """Construct a local BBOB function; no suite/package lookup is performed."""
    return BBOBProblem(fid, instance, dimension)


def evaluate(function_id: int, x, instance: int = 1):
    """One-shot evaluation; reuse get_problem() in optimization loops."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional point")
    with get_problem(function_id, instance, len(x)) as problem:
        return problem(x)
