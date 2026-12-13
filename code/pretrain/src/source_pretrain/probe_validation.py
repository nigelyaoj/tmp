"""Check the analytical probe protocol and identify the exact local corpus."""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from bbob_history.manifest import load_manifest
from .analytic_probe import AnalyticSuite, initial_population
from .common import json_hash


def _check_case(path, run):
    d = run.dim
    expected = {
        "populations": (np.float32, (100, 100, d)),
        "fitnesses": (np.float64, (100, 100)),
        "transition_delta": (np.float32, (99, 100, d)),
        "moved": (np.bool_, (99, 100)),
    }
    with np.load(path, allow_pickle=False) as raw:
        if set(raw.files) != expected.keys():
            raise ValueError(f"{path.name}: unexpected NPZ fields {raw.files}")
        arrays = {name: raw[name] for name in expected}
    for field, (dtype, shape) in expected.items():
        array = arrays[field]
        if array.dtype != dtype or array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"{path.name}:{field}: invalid dtype, shape or nonfinite values")

    x, y = arrays["populations"], arrays["fitnesses"]
    moved, delta = arrays["moved"], arrays["transition_delta"]
    if not np.array_equal(x[0], initial_population(run.function_id, d)):
        raise ValueError(f"{path.name}: initial population differs from its fixed seed")
    if np.abs(x).max() > 1.0:
        raise ValueError(f"{path.name}: coordinates exceed the analytic domain")
    # Delta is the pre-selection displacement, even for rejected proposals.
    # For accepted coordinates it must describe exactly the stored FP32 move.
    displacement = (x[1:].astype(np.float64) - x[:-1]).astype(np.float32)
    if (not np.array_equal(delta[moved], displacement[moved])
            or np.any(displacement[~moved] != 0)):
        raise ValueError(f"{path.name}: selection is inconsistent with the stored transitions")
    candidates = x[:-1].astype(np.float64) + delta
    if np.abs(candidates).max() > 1 + np.finfo(np.float32).eps:
        raise ValueError(f"{path.name}: a proposed coordinate exceeds its bounds")

    objective = AnalyticSuite.get_problem(run.function_id, d)
    computed = objective(x)
    if not np.allclose(y, computed, rtol=1e-10, atol=1e-12):
        error = float(np.abs(y - computed).max())
        raise ValueError(f"{path.name}: fitnesses disagree with the analytic objective "
                         f"(max absolute error {error:.6g}, rtol=1e-10, atol=1e-12)")
    tolerance = 1e-12 + 1e-10 * np.abs(y[:-1])
    if np.any(y[1:] - y[:-1] > tolerance):
        raise ValueError(f"{path.name}: post-selection fitness increased")
    return {name: hashlib.sha256(value.tobytes(order="C")).hexdigest()
            for name, value in arrays.items()}


def validate_corpus(root, *, reference=None, strict_reference=False, expect_corpus_sha256=None):
    """Return field hashes and a report; references and cross-node pins are independent."""
    root = Path(root)
    manifest = load_manifest(root / "manifest.json")
    cases = {(uid, dim) for uid in (-1, -2, -3) for dim in range(10, 101, 10)}
    if (manifest.split != "validation" or manifest.history_length != 1
            or len(manifest.runs) != len(cases)
            or {(r.function_id, r.dim) for r in manifest.runs} != cases):
        raise ValueError("Expected 30 validation cases covering three objectives and D10–D100")
    hashes = {}
    for run in manifest.runs:
        name = f"analytic_{abs(run.function_id)}_d{run.dim}.npz"
        if ((run.instance_id, run.repeat_id, run.population_size, run.generations) != (1, 0, 100, 99)
                or run.teacher_name != "v10_gaussian" or run.storage_member
                or Path(run.path).name != name):
            raise ValueError(f"Unexpected probe manifest record for {name}")
        hashes[name] = _check_case(root / name, run)
    if {p.name for p in root.glob("*.npz")} != hashes.keys():
        raise ValueError("Probe files on disk do not match the 30 manifest records")
    digest = json_hash(hashes)
    if expect_corpus_sha256 is not None and digest != expect_corpus_sha256:
        raise ValueError(f"Probe corpus SHA-256 {digest} differs from the pinned {expect_corpus_sha256}")
    matches = None if reference is None else reference == hashes
    if strict_reference and not matches:
        raise ValueError("Probe hashes differ from the published reference in strict mode")
    mismatches = Counter()
    if reference is not None:
        for name, fields in hashes.items():
            mismatches.update(key for key, value in fields.items()
                              if reference.get(name, {}).get(key) != value)
    return hashes, {
        "passed": True, "runs": len(hashes), "corpus_sha256": digest,
        "validation_mode": "strict_reference" if strict_reference else "semantic",
        "expected_hashes_matched": matches, "reference_mismatches": dict(mismatches),
    }
