"""Join returned per-repeat endpoints to available historical reference endpoints."""
import argparse
import csv
import gzip
import math
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

from .catalog import STAGES, load, cases
from .runner import LABELS
from .summary import save_csv

# The 233 OFM table and A800 OFM mirror cover the same experiments. Use one source.
TABLES = {
    "lowdim": "catalog/lowdim/runs_30methods.csv",
    "old_ofm_233": "catalog/lowdim/runs_2OFM_233.csv",
    "d70": "experiments/d70/summary/all_runs.csv",
    "highdim": "experiments/highdim_gpu/inventory/verified_endpoints.csv",
    "control": "catalog/endpoints/control18_runs.csv",
}


def key(row):
    dim = int(row.get("dimension") or row["dim"])
    f = row.get("task") or row["function"]
    return (row["suite"], str(f), dim, int(row["instance"]) if row.get("instance") else None, int(row["repeat"]))


def read(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def compare(archive, dest, summaries=None):
    groups = load()
    grid = {key(c):c for stage in STAGES for group in cases(groups,stage) for c in group}
    current = {}
    if summaries:
        for label in LABELS:
            rows = {}
            for r in read(summaries/label/"per_run.csv"):
                k = key(r)
                if (k in rows or k not in grid or r["checkpoint_id"] != label
                        or int(r['FE']) != grid[k]["budget"] or int(r['seed']) != grid[k]["seed"]):
                    raise ValueError(f"Unexpected/duplicate submitted endpoint {label} {k}")
                rows[k] = r
            current[label] = rows
    dest.mkdir(parents=True, exist_ok=True)
    covered, stats, seen = set(), defaultdict(Counter), set()
    fields = ("suite function dimension instance repeat seed FE archive method checkpoint_id metric direction "
              "baseline_endpoint ofm_endpoint initial_coordinates_same initial_fitness_same").split()
    context = gzip.open(dest/"paired_endpoints.csv.gz","wt",newline="") if summaries else nullcontext(None)
    with context as f:
        writer = csv.DictWriter(f, fields) if f else None
        if writer:
            writer.writeheader()
        for table, file in TABLES.items():
            for r in read(archive/file):
                k = key(r)
                if k not in grid:
                    continue
                case = grid[k]
                method = r.get("algorithm_id") or r["method"]
                counter = stats[table, method]
                seed, fe = int(r["seed"]), int(r.get("actual_FE") or r["FE"])
                if seed != case["seed"] or fe != case["budget"]:
                    counter["different_seed_or_FE"] += 1
                    continue
                identity = (table,method,k)
                if identity in seen:
                    raise ValueError(f"Duplicate archived endpoint {identity}")
                seen.add(identity)
                metric = "mean_test_return" if table == "control" else "best_raw"
                baseline = float(r[metric])
                if not math.isfinite(baseline):
                    raise ValueError(f"Nonfinite reference {identity}")
                counter["eligible"] += 1
                covered.add(k)
                for label, current_rows in current.items():
                    if k not in current_rows:
                        continue
                    new = float(current_rows[k][metric])
                    if not math.isfinite(new):
                        raise ValueError(f"Nonfinite result {label} {k}")
                    ofm = current_rows[k]
                    def same(field):
                        if r.get(field) and ofm.get(field):
                            return int(r[field] == ofm[field])
                        return ""
                    writer.writerow(dict(suite=k[0],function=k[1],dimension=k[2],instance=k[3],repeat=k[4],
                                         seed=seed,FE=fe,archive=table,method=method,checkpoint_id=label,
                                         metric=metric,direction="maximize" if table=="control" else "minimize",
                                         baseline_endpoint=baseline,ofm_endpoint=new,
                                         initial_coordinates_same=same("initial_sha256"),
                                         initial_fitness_same=same("initial_fitness_sha256")))
                    counter[label] += 1
    save_csv(dest/"coverage_by_method.csv",["archive","method","eligible","different_seed_or_FE",*current],
             [dict(archive=table,method=method,**{k:c[k] for k in ("eligible","different_seed_or_FE",*current)})
              for (table,method),c in sorted(stats.items())])
    print(f"{len(covered)}/{len(grid)} planned repeat identities have at least one budget- and seed-matched archived endpoint.")
    for stage in STAGES:
        selected = [k for k,c in grid.items() if c["stage"]==stage]
        print(stage,sum(k in covered for k in selected),"/",len(selected))
    return stats


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--summaries",type=Path,help="Omit for an audit of archival coverage alone")
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    compare(a.archive,a.out,a.summaries)
