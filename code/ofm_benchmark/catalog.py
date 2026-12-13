"""Build/read the 611 problem definitions and 20 official seed values per problem."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path

STAGES = ("synthetic", "realworld", "control14", "highdim", "control4")
SLOW = {"brax_reacher", "brax_swimmer", "brax_halfcheetah", "brax_pusher"}
GROUP_COUNTS = (211, 271, 14, 111, 4)
CATALOG = Path(__file__).with_name("cases.json.gz")


def load():
    return json.loads(gzip.decompress(CATALOG.read_bytes()))


def cases(groups, stage):
    for g in groups:
        if g["stage"] == stage:
            base = {k: v for k, v in g.items() if k != "seeds"}
            yield [dict(base, repeat=r, seed=s) for r, s in enumerate(g["seeds"])]


def build(root):
    groups = {}

    def add(stage, suite, fid, dim, instance, name, budget, rep, seed):
        key = (stage, suite, fid, dim, instance)
        g = groups.setdefault(key, dict(stage=stage, suite=suite, function=fid, dimension=dim,
                                        instance=instance, problem_id=name, budget=budget, seeds=[None]*20))
        if g["seeds"][rep] not in (None, seed) or g["budget"] != budget or g["problem_id"] != name:
            raise ValueError(f"Inconsistent reference rows for {key}, repeat={rep}")
        g["seeds"][rep] = seed

    def read(path):
        with (root / path).open(newline="") as f:
            yield from csv.DictReader(f)

    for r in read("catalog/lowdim/runs_2OFM_233.csv"):
        s = r["suite"]
        stage = "realworld" if s in ("hpob", "protein", "uav") else "synthetic"
        add(stage, s, int(r["function"]), int(r["dimension"]), int(r["instance"]) if r["instance"] else None,
            r["problem_id"], int(r["FE"]), int(r["repeat"]), int(r["seed"]))
    for r in read("experiments/d70/summary/all_runs.csv"):
        if r["algorithm_id"] == "shade":
            f = int(r["function"])
            add("synthetic", "bbob", f, 70, 1, f"BBOB_F{f}_I1", int(r["FE"]), int(r["repeat"]), int(r["seed"]))
    for r in read("catalog/endpoints/control18_runs.csv"):
        task = r["task"]
        add("control4" if task in SLOW else "control14", r["suite"], task, int(r["dimension"]), None,
            task, int(r["FE"]), int(r["repeat"]), int(r["seed"]))
    archive = root / "sources/workstation/highdim_20261108"
    seeds = {(s, f, d, r): n for s, f, d, r, n in json.loads((archive/"historical_seeds.json").read_text())}
    for s, f, d in itertools.chain((("bbob", f, d) for d in (500,1000,3000,5000) for f in range(1,25)),
                                    (("cec2013-lsgo", f, 905 if f in (13,14) else 1000) for f in range(1,16))):
        for rep in range(20):
            seed = seeds.get((s, f, d, rep))
            if seed is None:
                material = f"metabbo-highdim-20261108-seeds-v1/{s}/{f}/{d}/{rep}".encode()
                seed = int.from_bytes(hashlib.sha256(material).digest()[:4], "big")
            add("highdim", s, f, d, 1, f"{s}_F{f}_I1", d*100, rep, seed)
    result = sorted(groups.values(), key=lambda g: (STAGES.index(g["stage"]), g["dimension"], g["suite"], g["function"]))
    if tuple(sum(g["stage"] == s for g in result) for s in STAGES) != GROUP_COUNTS or any(
            len(set(g["seeds"])) != 20 or None in g["seeds"] for g in result):
        raise ValueError("Archive does not span the expected case grid")
    return result


if __name__ == "__main__":
    import sys
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    payload = json.dumps(build(args.archive), separators=(",", ":")).encode()
    sys.stdout.buffer.write(gzip.compress(payload, mtime=0))
