"""Retry missing D10000 functions and assemble an audited 480-repeat result."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def write_json(path: Path, data: object) -> None:
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data,indent=2)+"\n")
    temporary.replace(path)


def collect(base: Path, retry: Path) -> dict:
    all_rows,functions,missing=[],[],[]
    base_config=json.loads((base/"config.json").read_text())
    for function in range(1,25):
        location=retry if function in (1,15) else base
        job=location/"problems"/f"f{function:02}"
        if not (job/"summary.json").exists():
            missing.append(function)
            continue
        summary=json.loads((job/"summary.json").read_text())
        rows=json.loads((job/"per_run.json").read_text())
        config=json.loads((job/"config.json").read_text())
        if config["checkpoint"]!=base_config["checkpoint"] or config["policy_batch"]!=20:
            raise ValueError(f"Inconsistent model or repeat batch for F{function}")
        if (len(rows)!=20 or {row['repeat'] for row in rows}!=set(range(20))
                or summary["final_check_max_error_over_tolerance"]>1):
            raise ValueError(f"Incomplete or unqualified endpoints for F{function}")
        for row in rows:
            expected_seed=int.from_bytes(hashlib.sha256(
                f"metabbo-highdim-20261108-seeds-v1/bbob/{function}/10000/{row['repeat']}".encode()).digest()[:4],"big")
            if (row["function"]!=function or row["dimension"]!=10000 or row["instance"]!=1
                    or row["FE"]!=1000000 or row["budget"]!=1000000 or row["seed"]!=expected_seed
                    or not math.isfinite(row["best_raw"])
                    or row["initial_fe"]+row["parent_fe"]+row["child_fe"]!=row["FE"]):
                raise ValueError(f"Invalid experiment contract or FE ledger for F{function}")
            all_rows.append(row)
        functions.append({**summary,"result_directory":str(job)})
    combined=retry/"combined"
    combined.mkdir(exist_ok=True)
    write_json(combined/"per_function.json",functions)
    write_json(combined/"per_run.json",all_rows)
    for name,rows in (("per_function.csv",[{k:v for k,v in s.items() if not isinstance(v,dict)} for s in functions]),
                      ("per_run.csv",all_rows)):
        if rows:
            with (combined/name).open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    summary=dict(complete=not missing,functions=len(functions),repeats=len(all_rows),missing_functions=missing,
                 search_evaluations=sum(row["FE"] for row in all_rows),
                 original_attempt_wall_seconds=json.loads((base/"summary.json").read_text())["wall_seconds"],
                 timing_note="Merged original run and separate retries; not one uninterrupted eight-GPU suite timing.")
    write_json(combined/"summary.json",summary)
    return summary


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.base,args.out=args.base.resolve(),args.out.resolve()
    root=Path(__file__).resolve().parent
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/"config.json").exists():
        raise ValueError("Use a fresh retry output directory")
    snapshot=args.out/"source"
    for package in ("gpu_large","gpu_incremental_ordered"):
        shutil.copytree(root/package,snapshot/package,
                        ignore=lambda directory,names:[n for n in names if Path(directory,n).is_dir()
                                                        or Path(n).suffix not in (".py",".cpp")])
    shutil.copy2(root/"results/rotation_d10000_f15_reference/summary.json",args.out/"f15_reference_evidence.json")
    base_config=json.loads((args.base/"config.json").read_text())
    started=time.perf_counter()
    write_json(args.out/"config.json",dict(base=str(args.base),functions=[1,15],gpus=[0,1],
               checkpoint=base_config["checkpoint"],dimension=10000,repeats=20,budget=1000000,
               started_utc=datetime.now(timezone.utc).isoformat(),
               source_sha256={str(p.relative_to(snapshot)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(snapshot.rglob('*')) if p.is_file()}))
    processes,logs={},[]
    try:
        for gpu,function in ((0,1),(1,15)):
            log=(args.out/f"gpu{gpu}_worker.log").open("w",buffering=1)
            logs.append(log)
            env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"1",
                 "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OFM_HIGH_BBOB":"cuda",
                 "PYTHONPATH":f"{snapshot}:{root/'code'}:{root/'code/pretrain/src'}",
                 "TMPDIR":str(root/"scratch_tmp")}
            processes[gpu]=subprocess.Popen([sys.executable,"-u","-m","gpu_large.run",
                "--checkpoint",base_config["checkpoint"],"--out",str(args.out),"--dimension","10000",
                "--budget","1000000","--repeats","20","--worker-label",f"gpu{gpu}",
                "--functions",str(function)],cwd=snapshot,env=env,stdout=log,stderr=subprocess.STDOUT)
        write_json(args.out/"pids.json",{gpu:p.pid for gpu,p in processes.items()})
        while any(p.poll() is None for p in processes.values()):
            write_json(args.out/"status.json",dict(elapsed_seconds=time.perf_counter()-started,
                       exit_codes={gpu:p.poll() for gpu,p in processes.items()},
                       completed=[int(p.parent.name[1:]) for p in sorted((args.out/"problems").glob('*/summary.json'))]))
            time.sleep(15)
    finally:
        for p in processes.values():
            if p.poll() is None:p.terminate()
        for log in logs:log.close()
    summary=collect(args.base,args.out)
    summary.update(retry_wall_seconds=time.perf_counter()-started,
                   exit_codes={gpu:p.poll() for gpu,p in processes.items()})
    write_json(args.out/"summary.json",summary)
    print(json.dumps(summary),flush=True)
    if not summary["complete"]:raise SystemExit(1)


if __name__=="__main__":
    main()
