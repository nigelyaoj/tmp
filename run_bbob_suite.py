"""Measure all 24 BBOB problems at D5000 using eight independent GPU workers."""
from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any


# Start expensive second-rotation and peak/frequency objectives first. Idle
# devices take the next problem, rather than waiting for a fixed group of three.
FUNCTION_ORDER = (24, 12, 15, 16, 17, 18, 7, 21, 23, 22, 19, 9,
                  6, 13, 10, 11, 14, 20, 3, 4, 8, 2, 5, 1)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def source_hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.py")) if not p.name.startswith(".")}


def gpu_inventory() -> list[list[str]]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version",
         "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=15)
    return [[value.strip() for value in row] for row in csv.reader(result.stdout.splitlines())]


def inspect_gpu_jobs(gpus: list[int], inventory: list[list[str]], allow_shared: bool) -> list[list[str]]:
    selected = {row[1] for row in inventory if int(row[0]) in gpus}
    if len(selected) != len(gpus):
        raise ValueError("Requested GPU indices do not exist")
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
         "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=15)
    occupied = [row for row in csv.reader(result.stdout.splitlines())
                if row and row[0].strip() in selected]
    if occupied and not allow_shared:
        raise RuntimeError(f"Selected GPUs have existing compute jobs; no jobs were stopped: {occupied}")
    return occupied


@dataclass
class Worker:
    function: int
    gpu: int
    process: subprocess.Popen
    started: float
    started_utc: str
    output: Path


def validate_completed(output: Path, function: int) -> tuple[dict, list[dict]]:
    summary = read_json(output / "summary.json")
    rows = read_json(output / "per_run.json")
    if (summary["function"], summary["dimension"], summary["repeats"],
            summary["budget_per_repeat"]) != (function, 5000, 20, 500000):
        raise ValueError(f"F{function}: unexpected summary protocol")
    if len(rows) != 20 or sorted(r["repeat"] for r in rows) != list(range(20)):
        raise ValueError(f"F{function}: incomplete repeat indices")
    for row in rows:
        if row["FE"] != 500000 or row["instance"] != 1 or row["function"] != function:
            raise ValueError(f"F{function}: mismatched instance or FE ledger")
        tolerance = 1e-10 + 1e-10 * abs(row["cpu_winner_raw"] - row["optimum"])
        if abs(row["best_raw"] - row["cpu_winner_raw"]) > tolerance:
            raise ValueError(f"F{function}: final archived-reference check failed")
    return summary, rows


def launch(function: int, gpu: int, args, root: Path, snapshot: Path) -> Worker:
    output = args.out / "problems" / f"f{function:02}"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OFM_HIGH_BBOB": "cuda",
           "PYTHONPATH": os.pathsep.join(map(str, (snapshot, root / "code", root / "code/pretrain/src")))}
    command = [sys.executable, "-u", "-m", "gpu_incremental.run", "--checkpoint", str(args.checkpoint),
               "--assets", str(args.assets), "--out", str(output), "--dimension", "5000",
               "--function", str(function), "--repeats", "20"]
    started, started_utc = time.perf_counter(), utc_now()
    with (output / "worker.log").open("a") as log:
        process = subprocess.Popen(command, cwd=snapshot, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    write_json(output / "launch.json", dict(command=command, gpu=gpu, pid=process.pid,
                                            started_utc=started_utc, cwd=str(snapshot)))
    return Worker(function, gpu, process, started, started_utc, output)


def collect_results(args, records: list[dict], attempt: dict, attempts: list[dict]) -> dict:
    functions, repeats = [], []
    failed = {r["function"]: r for r in records if r["status"] != "completed"}
    for function in range(1, 25):
        output = args.out / "problems" / f"f{function:02}"
        if not (output / "summary.json").exists():
            continue
        summary, rows = validate_completed(output, function)
        repeats.extend(rows)
        launch_record = read_json(output / "launch.json")
        worker_record = read_json(output / "worker_result.json")
        functions.append(dict(function=function, gpu=launch_record["gpu"],
                              worker_wall_seconds=worker_record["worker_wall_seconds"],
                              setup_search_seconds=summary["end_to_end_seconds"],
                              model_load_seconds=summary["load_seconds"],
                              setup_seconds=summary["setup_seconds"],
                              search_seconds=summary["search_seconds"],
                              rotation_setup_seconds=summary["stage_seconds"].get("rotation_setup", 0.),
                              objective_seconds=summary["stage_seconds"]["objective"],
                              proposal_seconds=summary["stage_seconds"]["proposal"],
                              final_diagnostic_seconds=summary["diagnostic_seconds"],
                              peak_allocated_gib=summary["peak_allocated_gib"],
                              mean_regret=summary["mean_regret"],
                              final_native_check_max_error=summary["final_cpu_check_max_error"]))
    for filename, rows in (("per_function.csv", functions), ("per_run.csv", repeats)):
        if rows:
            with (args.out / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    result = dict(complete=len(functions) == 24 and not failed, dimension=5000, instance=1,
                  repeats_per_problem=20, budget_per_repeat=500000, gpu_indices=args.gpus,
                  shared_gpus_allowed=args.allow_shared_gpus,
                  preexisting_gpu_jobs=read_json(args.out / "preexisting_gpu_jobs.json"),
                  completed_functions=len(functions), completed_repeats=len(repeats),
                  total_FE=sum(row["FE"] for row in repeats),
                  continuous_measurement=len(attempts) == 1 and attempt["previously_completed"] == 0,
                  suite_wall_seconds=attempt["wall_seconds"],
                  all_attempts_wall_seconds=sum(a["wall_seconds"] for a in attempts),
                  timing_scope="GPU scheduler start to final process exit; includes per-job model loading, setup, optimization, native verification, output and scheduling",
                  per_function=functions, failed=list(failed.values()))
    write_json(args.out / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs=8, default=list(range(8)))
    parser.add_argument("--allow-shared-gpus", action="store_true",
                        help="Record existing compute jobs and measure the current shared-load conditions")
    args = parser.parse_args()
    args.checkpoint, args.assets, args.out = (p.resolve() for p in (args.checkpoint, args.assets, args.out))
    if len(set(args.gpus)) != 8 or not args.checkpoint.is_file() or not args.assets.is_dir():
        parser.error("Expected eight unique GPUs, an existing checkpoint and an asset directory")
    root = Path(__file__).resolve().parent
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "scheduler.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(checkpoint=str(args.checkpoint), checkpoint_bytes=args.checkpoint.stat().st_size,
                      checkpoint_mtime_ns=args.checkpoint.stat().st_mtime_ns, assets=str(args.assets),
                      dimension=5000, repeats=20, budget=500000, instance=1, gpus=args.gpus,
                      allow_shared_gpus=args.allow_shared_gpus,
                      function_order=FUNCTION_ORDER, source_sha256=source_hashes(root / "gpu_incremental"),
                      support_source_sha256=source_hashes(root / "code"))
        # Round-trip normalizes tuples, so resume comparison uses the saved form.
        config = json.loads(json.dumps(config))
        if (args.out / "config.json").exists() and read_json(args.out / "config.json") != config:
            raise ValueError("Existing suite configuration differs; choose a new output directory")
        write_json(args.out / "config.json", config)
        if (args.out / "summary.json").exists() and read_json(args.out / "summary.json")["complete"]:
            print(json.dumps(read_json(args.out / "summary.json")), flush=True)
            return
        inventory = gpu_inventory()
        write_json(args.out / "gpu_inventory.json", inventory)
        occupied = inspect_gpu_jobs(args.gpus, inventory, args.allow_shared_gpus)
        write_json(args.out / "preexisting_gpu_jobs.json", occupied)
        snapshot = args.out / "source"
        destination = snapshot / "gpu_incremental"
        if not destination.exists():
            shutil.copytree(root / "gpu_incremental", destination,
                            ignore=lambda directory, names: [n for n in names if n.startswith(".") or
                                                               Path(directory, n).is_dir() or
                                                               not n.endswith((".py", ".md"))])
        if source_hashes(destination) != config["source_sha256"]:
            raise ValueError("Suite source snapshot differs from its recorded manifest")
        pending = deque()
        completed_before = 0
        for function in FUNCTION_ORDER:
            output = args.out / "problems" / f"f{function:02}"
            if (output / "summary.json").exists():
                validate_completed(output, function)
                completed_before += 1
            else:
                pending.append(function)
        attempts = read_json(args.out / "attempts.json") if (args.out / "attempts.json").exists() else []
        started = time.perf_counter()
        attempt = dict(started_utc=utc_now(), previously_completed=completed_before)
        running: dict[int, Worker] = {}
        records: list[dict] = []
        telemetry_path = args.out / f"gpu_telemetry_attempt{len(attempts)+1}.csv"
        try:
            with telemetry_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["utc", "index", "memory_used_mib", "memory_total_mib", "utilization_percent", "power_watts"])
                last_sample = -10.
                while pending or running:
                    for gpu in args.gpus:
                        if gpu not in running and pending:
                            worker = launch(pending.popleft(), gpu, args, root, snapshot)
                            running[gpu] = worker
                            print(json.dumps(dict(event="started", function=worker.function, gpu=gpu,
                                                  pid=worker.process.pid, utc=worker.started_utc)), flush=True)
                    for gpu, worker in list(running.items()):
                        code = worker.process.poll()
                        if code is None:
                            continue
                        error = None
                        if code == 0:
                            try:
                                validate_completed(worker.output, worker.function)
                            except Exception as failure:
                                error = str(failure)
                        record = dict(function=worker.function, gpu=gpu, exit_code=code,
                                      status="completed" if code == 0 and error is None else "failed",
                                      worker_wall_seconds=time.perf_counter()-worker.started,
                                      started_utc=worker.started_utc, finished_utc=utc_now(), error=error)
                        write_json(worker.output / "worker_result.json", record)
                        records.append(record)
                        del running[gpu]
                        print(json.dumps(dict(event="finished", **record)), flush=True)
                    elapsed = time.perf_counter()-started
                    write_json(args.out / "status.json", dict(elapsed_seconds=elapsed,
                               completed_before=completed_before, pending=list(pending), finished=records,
                               running=[dict(function=w.function, gpu=w.gpu, pid=w.process.pid,
                                             elapsed_seconds=time.perf_counter()-w.started) for w in running.values()]))
                    if elapsed-last_sample >= 10:
                        query = subprocess.run(["nvidia-smi", "-i", ",".join(map(str, args.gpus)),
                                                "--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw",
                                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
                        if query.returncode:
                            raise RuntimeError(query.stderr.strip())
                        for row in csv.reader(query.stdout.splitlines()):
                            writer.writerow([utc_now(), *(value.strip() for value in row)])
                        stream.flush()
                        last_sample = elapsed
                    if pending or running:
                        time.sleep(1)
        finally:
            # Only terminate children created by this scheduler if it aborts.
            for worker in running.values():
                worker.process.terminate()
            for worker in running.values():
                try:
                    worker.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    worker.process.kill()
                    worker.process.wait()
            attempt.update(finished_utc=utc_now(), wall_seconds=time.perf_counter()-started)
            attempts.append(attempt)
            write_json(args.out / "attempts.json", attempts)
        summary = collect_results(args, records, attempt, attempts)
        print(json.dumps({k: v for k, v in summary.items() if k != "per_function"}), flush=True)
        if not summary["complete"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
