"""Compare the packaged GPU evaluation against the original reference."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from soea import load_problem
from evaluator import BBOB, CEC2013


def elapsed(callback,points):
    callback(points)
    times=[]
    for _ in range(3):
        start=time.perf_counter()
        callback(points)
        times.append(time.perf_counter()-start)
    return float(np.median(times))


def check(suite,fid,d,device,external,batches):
    rng=np.random.default_rng(62711+fid+2*d)
    if suite=="bbob":
        start=time.monotonic()
        gpu=BBOB(fid,d,1,device,"cuda")
        init=time.monotonic()-start
        cpu=load_problem(suite,fid,d) if external else gpu
        cpu_eval=cpu.eval_many if external else gpu.eval_many_cpu
        xopt=gpu.xopt
    else:
        cpu=load_problem(suite,fid,d)
        start=time.monotonic()
        gpu=CEC2013(cpu,device,"cuda")
        init=time.monotonic()-start
        cpu_eval=cpu.eval_many
        xopt=cpu.optimum_x
    try:
        lo,hi=gpu.lower_bounds,gpu.upper_bounds
        random=rng.uniform(lo,hi,(max(16,max(batches)),d))
        fixtures=np.vstack([random[:16],lo,hi,np.zeros(d),hi+1.])
        if xopt is not None:
            fixtures=np.vstack([fixtures,*[xopt+sigma*rng.normal(size=d) for sigma in (0.,1e-8,1e-4,0.1)]])
        reference=cpu_eval(fixtures)
        gpu.reset()
        actual=gpu.eval_many(fixtures)
        if gpu.evaluations!=len(fixtures):
            raise RuntimeError("GPU FE counter mismatch")
        if suite=="bbob":
            np.testing.assert_array_equal(actual,reference)
            if external:
                np.testing.assert_array_equal(gpu.xopt,cpu.xopt)
                np.testing.assert_equal(gpu.optimum,cpu.optimum)
        else:
            np.testing.assert_allclose(actual,reference,rtol=1e-9,atol=1e-6)
        order=rng.permutation(len(fixtures))
        np.testing.assert_array_equal(gpu.eval_many(fixtures[order]),actual[order])
        np.testing.assert_array_equal(gpu.eval_many(fixtures[:1]),actual[:1])
        timings=[]
        for n in batches:
            points=random[:n]
            c=elapsed(cpu_eval,points)
            g=elapsed(gpu.eval_many,points)
            timings.append(dict(batch=n,cpu_ms=1000*c,gpu_ms=1000*g,speedup=c/g))
        row=dict(suite=suite,function=fid,dimension=d,gpu=device,external_reference=external or suite!="bbob",
                 initialization_seconds=init,points=len(fixtures),gpu_points=gpu.gpu_fe,
                 gpu_rotations=getattr(gpu.gpu,"rotations_constructed",0),
                 max_scaled_error=float(np.max(np.abs(reference-actual)/np.maximum(1.,np.abs(reference)))),
                 max_absolute_error=float(np.abs(reference-actual).max()),timings=timings)
        return row
    finally:
        gpu.close()
        if suite=="bbob" and external:
            cpu.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",choices=("bbob","cec2013-lsgo"),required=True)
    p.add_argument("--functions",type=int,nargs="+")
    p.add_argument("--dimension",type=int)
    p.add_argument("--gpu",type=int,default=6)
    p.add_argument("--batches",type=int,nargs="+",default=(1,16,100,256))
    p.add_argument("--external",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.suite=="bbob" and a.dimension is None:
        p.error("--dimension is required for BBOB")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("SOEA_ROTATION_CACHE",str(HERE.parent/"cache/rotations"))
    ids=a.functions or range(1,25 if a.suite=="bbob" else 16)
    records=[]
    for fid in ids:
        d=a.dimension if a.suite=="bbob" else 905 if fid in (13,14) else 1000
        print(f"{a.suite} F{fid:02d} D{d} starting",flush=True)
        row=check(a.suite,fid,d,a.gpu,a.external,a.batches)
        records.append(row)
        tmp=a.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")
        tmp.replace(a.output)
        print(json.dumps(row),flush=True)


if __name__=="__main__":
    main()
