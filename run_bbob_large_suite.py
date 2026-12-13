"""Launch one persistent BF16 model per GPU for the complete D10000 suite."""
from __future__ import annotations

import argparse
import csv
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


FUNCTION_ORDER = [24,12,15,16,17,18,7,21,23,22,19,9,6,13,10,11,14,20,3,4,8,2,5,1]


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2)+"\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--dimension", type=int, default=10000)
    parser.add_argument("--budget", type=int, default=1000000)
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus) or not args.checkpoint.is_file():
        parser.error("Expected distinct GPUs and an existing checkpoint")
    qualification = json.loads(args.validation.read_text())
    if not qualification.get("passed") or len(qualification.get("checks",[])) != 48:
        raise ValueError("Full 500D/1000D, F1..F24 initializer validation must pass before launch")
    root = Path(__file__).resolve().parent
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"scheduler.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.out/"config.json").exists():
            raise ValueError("Use a fresh suite output directory")
        snapshot = args.out/"source"
        for package in ("gpu_large", "gpu_incremental_ordered"):
            shutil.copytree(root/package, snapshot/package,
                            ignore=lambda directory,names: [n for n in names if Path(directory,n).is_dir()
                                                            or Path(n).suffix not in (".py",".cpp")])
        hashes = {str(p.relative_to(snapshot)):hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(snapshot.rglob('*')) if p.is_file()}
        shards = {gpu:FUNCTION_ORDER[i::len(args.gpus)] for i,gpu in enumerate(args.gpus)}
        preexisting = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid,used_memory",
                                               "--format=csv,noheader"],text=True)
        started = time.perf_counter()
        config = dict(checkpoint=str(args.checkpoint), dimension=args.dimension, budget_per_repeat=args.budget,
                      repeats=20, instance=1, functions=FUNCTION_ORDER, shards=shards, persistent_model=True,
                      source_sha256=hashes, qualification=qualification,
                      preexisting_gpu_processes=preexisting,
                      started_utc=datetime.now(timezone.utc).isoformat())
        write_json(args.out/"config.json",config)
        processes,logs = {},[]
        try:
            for gpu,functions in shards.items():
                log=(args.out/f"gpu{gpu}_worker.log").open("w",buffering=1)
                logs.append(log)
                env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"1",
                     "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OFM_HIGH_BBOB":"cuda",
                     "PYTHONPATH":f"{snapshot}:{root/'code'}:{root/'code/pretrain/src'}",
                     "TMPDIR":str(root/"scratch_tmp")}
                command=[sys.executable,"-u","-m","gpu_large.run","--checkpoint",str(args.checkpoint),
                         "--out",str(args.out),"--dimension",str(args.dimension),"--budget",str(args.budget),
                         "--repeats","20","--worker-label",f"gpu{gpu}","--functions",*map(str,functions)]
                processes[gpu]=subprocess.Popen(command,env=env,cwd=snapshot,stdout=log,stderr=subprocess.STDOUT)
            write_json(args.out/"pids.json",{gpu:p.pid for gpu,p in processes.items()})
            with (args.out/"gpu_telemetry.csv").open("w",newline="") as telemetry:
                writer=csv.writer(telemetry)
                writer.writerow(["utc","gpu","used_mib","total_mib","utilization","power_watts"])
                while any(process.poll() is None for process in processes.values()):
                    status=dict(elapsed_seconds=time.perf_counter()-started,
                                exit_codes={gpu:p.poll() for gpu,p in processes.items()},
                                completed=[int(p.parent.name[1:]) for p in sorted((args.out/"problems").glob('*/summary.json'))])
                    write_json(args.out/"status.json",status)
                    query=subprocess.run(["nvidia-smi","--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw",
                                          "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=20)
                    if query.returncode==0:
                        for row in csv.reader(query.stdout.splitlines()):
                            writer.writerow([datetime.now(timezone.utc).isoformat(),*map(str.strip,row)])
                        telemetry.flush()
                    time.sleep(15)
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.terminate()
            for log in logs:
                log.close()
        summaries=[]
        per_run=[]
        for function in range(1,25):
            job=args.out/"problems"/f"f{function:02}"
            if (job/"summary.json").exists():
                summaries.append(json.loads((job/"summary.json").read_text()))
                per_run.extend(json.loads((job/"per_run.json").read_text()))
        write_json(args.out/"per_function.json",summaries)
        write_json(args.out/"per_run.json",per_run)
        for filename,rows in (("per_run.csv",per_run),("per_function.csv",[
            {key:value for key,value in row.items() if not isinstance(value,dict)} for row in summaries])):
            if rows:
                with (args.out/filename).open("w",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                    writer.writeheader();writer.writerows(rows)
        complete=(len(summaries)==24 and len(per_run)==480
                  and all(row["FE"]==args.budget for row in per_run))
        summary=dict(complete=complete,wall_seconds=time.perf_counter()-started,
                     completed_functions=len(summaries),completed_repeats=len(per_run),
                     missing_functions=sorted(set(range(1,25))-{s["function"] for s in summaries}),
                     search_evaluations=sum(row["FE"] for row in per_run),
                     exit_codes={gpu:p.poll() for gpu,p in processes.items()})
        write_json(args.out/"summary.json",summary)
        print(json.dumps(summary),flush=True)
        if not complete:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
