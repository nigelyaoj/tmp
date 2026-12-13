"""Compare one full D10000 GPU rotation against native scalar MGS."""
from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from gpu_large.instances import normal_values
from gpu_large.rotation_mgs import orthogonalize


def main() -> None:
    root=Path(__file__).resolve().parent
    out=root/"results/rotation_d10000_f15_reference"
    out.mkdir(parents=True,exist_ok=True)
    d,seed=10000,1010015
    torch.set_num_threads(1)
    started=time.perf_counter()
    columns=normal_values(d*d,seed,out/"native_build").reshape(d,d)
    gpu=torch.as_tensor(columns.T.copy(),device="cuda",dtype=torch.float64)
    gpu=orthogonalize(gpu)
    torch.cuda.synchronize()
    print(json.dumps(dict(event="gpu_ready",seconds=time.perf_counter()-started)),flush=True)
    source=root/"gpu_large/random_stream.cpp"
    fingerprint=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    reference=ctypes.CDLL(str(out/"native_build"/f"bbob_stream_{fingerprint}.so")).bbob_reference_mgs
    reference.argtypes=[ctypes.c_void_p,ctypes.c_int64]
    reference.restype=None
    cpu_start=time.perf_counter()
    reference(columns.ctypes.data,d)
    cpu_seconds=time.perf_counter()-cpu_start
    actual=gpu.cpu().numpy()
    expected=columns.T
    generator=torch.Generator(device="cuda").manual_seed(seed+20261211)
    vectors=torch.randn((d,8),generator=generator,device="cuda",dtype=torch.float64)
    residual=float((gpu.T@(gpu@vectors)-vectors).abs().max())
    result=dict(dimension=d,seed=seed,matrix_elements=d*d,
                bitwise_equal=bool(np.array_equal(actual,expected)),
                max_error=float(np.max(np.abs(actual-expected))),
                orthogonality_probe_max_error=residual,cpu_reference_seconds=cpu_seconds,
                total_seconds=time.perf_counter()-started)
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
