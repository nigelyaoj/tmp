"""Build the current-card auto routing policy from completed timing receipts."""
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent
REPORTS=ROOT.parent/"validation/cuda"
DATASETS=("cec2013.json","bbob_500_final.json","bbob_1000_final.json",
          "bbob_5000_final.json","bbob_5000_composed_final.json")


def main():
    paths=[REPORTS/name for name in DATASETS]
    paths+=sorted(REPORTS.glob("bbob_5000_part_*.json"))
    records=[r for path in paths if path.is_file() for r in json.loads(path.read_text())]
    policy={}
    summary={}
    for row in records:
        suite,fid,d=(row[k] for k in ("suite","function","dimension"))
        key=f"{suite}/{fid}/{d}"
        samples=row["timings"]
        prefix=f"{suite}/D{d}"
        group=summary.setdefault(prefix,{"validated":[],"gpu_eligible":[],"batch100_speedup":[]})
        group["validated"].append(fid)
        if not row["gpu_points"]:
            continue
        group["gpu_eligible"].append(fid)
        threshold=10**9
        for i,t in enumerate(samples):
            if t["speedup"]>=1.2 and all(larger["speedup"]>=1.05 for larger in samples[i:]):
                threshold=t["batch"]
                break
        policy[key]=threshold
        for t in samples:
            if t["batch"]==100:
                group["batch100_speedup"].append(t["speedup"])
    for view in summary.values():
        view["validated"].sort()
        view["gpu_eligible"].sort()
        times=view["batch100_speedup"]
        view["batch100_speedup"]={"min":min(times),"median":median(times),"max":max(times)} if times else None
    for path, data in ((ROOT/"policy.json",policy),(REPORTS/"SUMMARY.json",summary)):
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
        temp.replace(path)
    print(json.dumps(summary))


if __name__=="__main__":
    main()
