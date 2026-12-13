"""GPU modified Gram-Schmidt preserving each column's native operation order.

Right-looking MGS updates all future columns in parallel. Every individual
column still receives projections 0,1,...,i-1 in the same order as native
left-looking MGS, and each dot product sums coordinates sequentially.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _norm(X, NORM, D: tl.constexpr, COLUMN):
    total = tl.full((), 0., tl.float64)
    for k in range(D):
        value = tl.load(X + k * D + COLUMN)
        total = total + value * value
    tl.store(NORM, tl.sqrt(total))


@triton.jit
def _normalize(X, NORM, D: tl.constexpr, COLUMN, BLOCK: tl.constexpr):
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + k * D + COLUMN, k < D, other=0.)
    norm = tl.load(NORM)
    tl.store(X + k * D + COLUMN, value / norm, k < D)


@triton.jit
def _projections(X, COEFFICIENTS, D: tl.constexpr, COLUMN, BLOCK: tl.constexpr):
    column = COLUMN + 1 + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0., tl.float64)
    for k in range(D):
        basis = tl.load(X + k * D + COLUMN)
        value = tl.load(X + k * D + column, column < D, other=0.)
        total = total + value * basis
    tl.store(COEFFICIENTS + column, total, column < D)


@triton.jit
def _subtract(X, COEFFICIENTS, D: tl.constexpr, COLUMN, BLOCK: tl.constexpr):
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    width = D - COLUMN - 1
    row, column = linear // width, COLUMN + 1 + linear % width
    valid = row < D
    value = tl.load(X + row * D + column, valid, other=0.)
    basis = tl.load(X + row * D + COLUMN, valid, other=0.)
    coefficient = tl.load(COEFFICIENTS + column, valid, other=0.)
    tl.store(X + row * D + column, value - coefficient * basis, valid)


def orthogonalize(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.dtype != torch.float64:
        raise ValueError("MGS requires a square FP64 Gaussian matrix")
    matrix = matrix.contiguous()
    d = len(matrix)
    norm = matrix.new_empty(())
    coefficients = matrix.new_empty(d)
    for column in range(d):
        _norm[(1,)](matrix, norm, d, column, num_warps=1, enable_fp_fusion=False)
        _normalize[(triton.cdiv(d,256),)](matrix, norm, d, column, 256, enable_fp_fusion=False)
        remaining = d-column-1
        if remaining:
            _projections[(triton.cdiv(remaining,32),)](matrix, coefficients, d, column, 32,
                                                       num_warps=1, enable_fp_fusion=False)
            _subtract[(triton.cdiv(d*remaining,256),)](matrix, coefficients, d, column, 256,
                                                      enable_fp_fusion=False)
    return matrix
