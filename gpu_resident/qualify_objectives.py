"""Check all GPU BBOB scorers against archived high-dimensional objectives."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import torch

from .objective import build_objective


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--dimensions",type=int,nargs="+",default=[500,1000])
    parser.add_argument("--functions",type=int,nargs="+",default=list(range(1,25)))
    parser.add_argument("--probe-count",type=int,default=2000,
                        help="Default matches 20 repeats times 100 candidates")
    args = parser.parse_args()
    torch.set_num_threads(1)
    records = []
    args.out.mkdir(parents=True,exist_ok=True)
    for d in args.dimensions:
        for f in args.functions:
            started = time.perf_counter()
            try:
                obj = build_objective(args.assets,f,d,torch.device("cuda:0"),probe_count=args.probe_count)
                record = dict(dimension=d,function=f,passed=True,**obj.qualification)
                del obj
                gc.collect()
            except Exception as error:
                record = dict(dimension=d,function=f,passed=False,error=str(error))
            record["seconds"] = time.perf_counter()-started
            records.append(record)
            (args.out/f"d{d}_f{f:02}.json").write_text(json.dumps(record,indent=2))
            print(json.dumps(record),flush=True)
    (args.out/"summary.json").write_text(json.dumps(records,indent=2))
    if not all(r["passed"] for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
