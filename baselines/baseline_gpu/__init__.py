"""Frozen BBOB baseline adapters with independent group RNG streams."""
from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
VENDOR = ROOT / "vendor"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["HD_LEGACY_ROOT"] = str(VENDOR)
os.environ["HD_MODEL_DEVICE"] = "cpu"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.path[:0] = [str(VENDOR), str(REPO), str(REPO/"code"), str(REPO/"code/pretrain/src")]
METHODS = {"pom": "pom_md_baseline", "metadistill_pom": "metadistill_pom",
           "lde": "lde_md_baseline", "evotf": "evotf", "gleet": "gleet", "rlepso": "rlepso"}
