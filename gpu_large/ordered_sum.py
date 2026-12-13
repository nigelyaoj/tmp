"""FP64 coordinate-order reduction for BBOB's cancellation-sensitive cosine sums."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ordered_sum(X, Y, ROWS: tl.constexpr, COLUMNS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    accumulator = tl.full((BLOCK,), 0., tl.float64)
    # Coordinate order matches the archived C++ loop. Never use tl.sum here.
    for column in range(COLUMNS):
        value = tl.load(X + column * ROWS + row, row < ROWS, other=0.)
        accumulator = accumulator + value
    tl.store(Y + row, accumulator, row < ROWS)


def sum_rows_in_order(values: torch.Tensor) -> torch.Tensor:
    if values.ndim != 2 or values.dtype != torch.float64 or not values.is_cuda:
        raise ValueError("Ordered BBOB summation requires an FP64 CUDA matrix [N,D]")
    rows, columns = values.shape
    output = values.new_empty((rows,))
    if rows:
        transposed = values.T.contiguous()
        _ordered_sum[(triton.cdiv(rows, 32),)](transposed, output, rows, columns, 32,
                                               num_warps=1, enable_fp_fusion=False)
    return output
