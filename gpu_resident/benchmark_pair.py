"""Launch one dimension per GPU and retain telemetry until both jobs finish."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs=2, default=[0, 1])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    package = root / "gpu_resident"
    validation = json.loads((package / "state_validation/summary.json").read_text())
    qualification = json.loads((package / "qualification_batch2000/summary.json").read_text())
    if not validation["all_exact"] or not validation["proposal"]["exact"]:
        raise ValueError("Search/proposal validation must pass before timing")
    if len(qualification) != 48 or not all(r["passed"] for r in qualification):
        raise ValueError("All 48 full-batch objective checks must pass before timing")
    processes: dict[int, subprocess.Popen] = {}
    records = []
    for dimension, gpu in zip((1000, 5000), args.gpus):
        out = package / f"bench_d{dimension}"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "PYTHONPATH": ".:code:code/pretrain/src", "OFM_HIGH_BBOB": "cuda"}
        command = [sys.executable, "-u", "-m", "gpu_resident.run", "--checkpoint",
                   str(args.checkpoint), "--assets", str(args.assets), "--out", str(out),
                   "--dimension", str(dimension), "--function", "10", "--repeats", "20"]
        with (package / f"bench_d{dimension}.log").open("w") as log:
            process = subprocess.Popen(command, cwd=root, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        processes[dimension] = process
        records.append(dict(dimension=dimension, gpu=gpu, pid=process.pid, command=command))
    (package / "benchmark_jobs.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(records), flush=True)
    with (package / "gpu_telemetry.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["utc", "index", "memory_used_mib", "memory_total_mib",
                         "utilization_percent", "power_watts"])
        while any(p.poll() is None for p in processes.values()):
            query = subprocess.run(["nvidia-smi", "-i", ",".join(map(str, args.gpus)),
                                    "--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                   timeout=15, check=True)
            now = datetime.now(timezone.utc).isoformat()
            for row in csv.reader(query.stdout.splitlines()):
                writer.writerow([now, *(x.strip() for x in row)])
            stream.flush()
            time.sleep(10)
    statuses = {d: p.wait() for d, p in processes.items()}
    (package / "benchmark_exit_codes.json").write_text(json.dumps(statuses, indent=2))
    print(json.dumps(statuses), flush=True)
    if any(statuses.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
