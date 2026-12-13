#!/usr/bin/env bash
# Source from any directory after activating a Python 3.11 BBOB environment.
OFM_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OFM_REPO_ROOT
export PYTHONPATH="$OFM_REPO_ROOT:$OFM_REPO_ROOT/code:$OFM_REPO_ROOT/code/pretrain/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OFM_HIGH_BBOB=cuda
export OFM_NATIVE_CACHE="${OFM_NATIVE_CACHE:-$OFM_REPO_ROOT/.cache/native}"
export SOEA_ROTATION_CACHE="${SOEA_ROTATION_CACHE:-$OFM_NATIVE_CACHE/rotations}"
export TMPDIR="${OFM_TMPDIR:-$OFM_REPO_ROOT/scratch_tmp}"
mkdir -p "$TMPDIR" "$OFM_NATIVE_CACHE" "$SOEA_ROTATION_CACHE"
