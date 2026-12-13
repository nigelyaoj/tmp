"""Time the complete D5000 suite with one persistent BF16 model per GPU."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime, timezone
import fcntl
import importlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import shutil
import sys
import time
import traceback

from run_bbob_suite import (FUNCTION_ORDER, gpu_inventory, inspect_gpu_jobs,
                            read_json, source_hashes, validate_completed, write_json)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def worker(gpu: int, tasks, events, checkpoint: str, assets: str, output: str, snapshot: str, code: str) -> None:
    out = Path(output)
    started = time.perf_counter()
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OFM_HIGH_BBOB="cuda")
    sys.path[:0] = [snapshot, code, str(Path(code) / "pretrain/src")]
    with (out / f"gpu{gpu}_worker.log").open("w", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            import gc
            import torch
            from causal_population.inference import load_policy
            runner = importlib.import_module("gpu_incremental_ordered.run")
            torch.set_num_threads(1)
            model, config = load_policy(Path(checkpoint), device="cuda:0")
            torch.cuda.synchronize()
            events.put(dict(event="ready", gpu=gpu, pid=os.getpid(),
                            startup_seconds=time.perf_counter()-started, utc=utc_now()))
            while True:
                function = tasks.get()
                if function is None:
                    break
                job_out = out / "problems" / f"f{function:02}"
                job_out.mkdir(parents=True, exist_ok=True)
                job_started, start_utc = time.perf_counter(), utc_now()
                events.put(dict(event="started", function=function, gpu=gpu, pid=os.getpid(), utc=start_utc))
                args = argparse.Namespace(checkpoint=Path(checkpoint), assets=Path(assets), out=job_out,
                                          dimension=5000, function=function, repeats=20, budget=None)
                record = dict(function=function, gpu=gpu, started_utc=start_utc)
                with (job_out / "worker.log").open("w", buffering=1) as job_log, redirect_stdout(job_log), redirect_stderr(job_log):
                    try:
                        runner.run_problem(args, model_bundle=(model, config))
                        validate_completed(job_out, function)
                        record.update(status="completed", error=None)
                    except Exception:
                        error = traceback.format_exc()
                        print(error, flush=True)
                        record.update(status="failed", error=error)
                record.update(worker_wall_seconds=time.perf_counter()-job_started, finished_utc=utc_now())
                write_json(job_out / "worker_result.json", record)
                events.put(dict(event="finished", **record))
                gc.collect()
                torch.cuda.empty_cache()
            events.put(dict(event="worker_exit", gpu=gpu, utc=utc_now()))
        except Exception:
            error = traceback.format_exc()
            print(error, flush=True)
            events.put(dict(event="worker_failed", gpu=gpu, error=error, utc=utc_now()))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs=8, default=list(range(8)))
    parser.add_argument("--allow-shared-gpus", action="store_true")
    args = parser.parse_args()
    args.checkpoint, args.assets, args.out = (p.resolve() for p in (args.checkpoint, args.assets, args.out))
    if len(set(args.gpus)) != 8 or not args.checkpoint.is_file():
        parser.error("Expected eight unique GPUs and an existing checkpoint")
    root = Path(__file__).resolve().parent
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "scheduler.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.out / "config.json").exists():
            raise ValueError("A complete timing measurement requires a fresh output directory")
        inventory = gpu_inventory()
        preexisting = inspect_gpu_jobs(args.gpus, inventory, args.allow_shared_gpus)
        config = dict(checkpoint=str(args.checkpoint), checkpoint_bytes=args.checkpoint.stat().st_size,
                      assets=str(args.assets), dimension=5000, instance=1, repeats=20, budget=500000,
                      gpus=args.gpus, function_order=FUNCTION_ORDER, persistent_model=True,
                      preexisting_gpu_jobs=preexisting,
                      source_sha256=source_hashes(root / "gpu_incremental_ordered"),
                      support_source_sha256=source_hashes(root / "code"))
        write_json(args.out / "config.json", config)
        write_json(args.out / "gpu_inventory.json", inventory)
        snapshot = args.out / "source"
        destination = snapshot / "gpu_incremental_ordered"
        shutil.copytree(root / "gpu_incremental_ordered", destination,
                        ignore=lambda directory, names: [n for n in names if n.startswith(".") or
                                                           Path(directory, n).is_dir() or
                                                           not n.endswith((".py", ".md"))])
        if source_hashes(destination) != config["source_sha256"]:
            raise ValueError("Copied source snapshot does not match its manifest")
        ctx = mp.get_context("spawn")
        tasks, events = ctx.Queue(), ctx.Queue()
        for function in FUNCTION_ORDER:
            tasks.put(function)
        for _ in args.gpus:
            tasks.put(None)
        started, start_utc = time.perf_counter(), utc_now()
        processes = {}
        startup, active, finished, failures = {}, {}, [], []
        last_sample = -10.
        try:
            for gpu in args.gpus:
                process = ctx.Process(target=worker, args=(gpu, tasks, events, str(args.checkpoint),
                                      str(args.assets), str(args.out), str(snapshot), str(root / "code")))
                process.start()
                processes[gpu] = process
            write_json(args.out / "pids.json", {gpu: process.pid for gpu, process in processes.items()})
            with (args.out / "gpu_telemetry.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["utc", "index", "memory_used_mib", "memory_total_mib", "utilization_percent", "power_watts"])
                while any(process.is_alive() for process in processes.values()):
                    try:
                        event = events.get(timeout=1)
                    except queue.Empty:
                        event = None
                    if event is not None:
                        print(json.dumps(event), flush=True)
                        kind, gpu = event["event"], event["gpu"]
                        if kind == "ready":
                            startup[gpu] = event
                        elif kind == "started":
                            active[gpu] = event
                        elif kind == "finished":
                            active.pop(gpu, None)
                            finished.append(event)
                        elif kind == "worker_failed":
                            active.pop(gpu, None)
                            failures.append(event)
                    elapsed = time.perf_counter()-started
                    write_json(args.out / "status.json", dict(started_utc=start_utc, elapsed_seconds=elapsed,
                               startup=startup, running=list(active.values()), finished=finished,
                               worker_failures=failures, pending=24-len(finished)-len(active)))
                    if elapsed-last_sample >= 10:
                        import subprocess
                        query = subprocess.run(["nvidia-smi", "-i", ",".join(map(str, args.gpus)),
                                                "--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw",
                                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
                        if query.returncode:
                            raise RuntimeError(query.stderr.strip())
                        for row in csv.reader(query.stdout.splitlines()):
                            writer.writerow([utc_now(), *(value.strip() for value in row)])
                        stream.flush()
                        last_sample = elapsed
            for process in processes.values():
                process.join()
        finally:
            for process in processes.values():
                if process.is_alive():
                    process.terminate()
            for process in processes.values():
                process.join(timeout=15)
                if process.is_alive():
                    process.kill()
                    process.join()
        wall_seconds = time.perf_counter()-started
        function_rows, repeat_rows, failed_functions = [], [], []
        for function in range(1, 25):
            job = args.out / "problems" / f"f{function:02}"
            if not (job / "summary.json").exists():
                failed_functions.append(function)
                continue
            summary, rows = validate_completed(job, function)
            record = read_json(job / "worker_result.json")
            function_rows.append(dict(function=function, gpu=record["gpu"],
                                      worker_wall_seconds=record["worker_wall_seconds"],
                                      setup_seconds=summary["setup_seconds"], search_seconds=summary["search_seconds"],
                                      setup_search_seconds=summary["end_to_end_seconds"],
                                      diagnostic_seconds=summary["diagnostic_seconds"],
                                      peak_allocated_gib=summary["peak_allocated_gib"], mean_regret=summary["mean_regret"],
                                      final_native_check_max_error=summary["final_cpu_check_max_error"]))
            repeat_rows.extend(rows)
        for filename, rows in (("per_function.csv", function_rows), ("per_run.csv", repeat_rows)):
            if rows:
                with (args.out / filename).open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
        summary = dict(complete=len(function_rows)==24 and not failures, suite_wall_seconds=wall_seconds,
                       started_utc=start_utc, finished_utc=utc_now(), dimension=5000, instance=1,
                       repeats_per_problem=20, budget_per_repeat=500000, completed_functions=len(function_rows),
                       completed_repeats=len(repeat_rows), total_FE=sum(r["FE"] for r in repeat_rows),
                       gpu_indices=args.gpus, preexisting_gpu_jobs=preexisting, persistent_model=True,
                       worker_startup=startup, worker_exit_codes={gpu:p.exitcode for gpu,p in processes.items()},
                       timing_scope="Eight worker launches through final worker exit, including imports, one model load per GPU, every objective setup/search/native check and artifacts",
                       per_function=function_rows, failed_functions=failed_functions, worker_failures=failures)
        write_json(args.out / "summary.json", summary)
        print(json.dumps({k:v for k,v in summary.items() if k!="per_function"}), flush=True)
        if not summary["complete"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
