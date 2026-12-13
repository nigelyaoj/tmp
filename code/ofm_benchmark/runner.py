"""Prepare a paired run and execute independent repeat batches on allocated GPUs."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import time
import threading
from contextlib import contextmanager
from pathlib import Path

from .catalog import CATALOG, STAGES, cases, load

LABELS = ("pretrain_e1", "rl_e1")


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(value, f, allow_nan=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def prepare(out, checkpoints, assets, lanes, synthetic_backend="cuda"):
    if synthetic_backend not in ("cpu", "cuda"):
        raise ValueError("Expected CPU or CUDA synthetic scoring")
    if not assets.is_dir() or any(not p.is_file() for p in checkpoints):
        raise ValueError("Both checkpoint files and the asset directory must exist")
    package = Path(__file__).resolve().parent
    policy = package.parent / "pretrain/src"
    sources = {f"{loc.name}/{p.relative_to(loc)}": file_sha(p)
               for loc in (package, policy) for p in sorted(loc.rglob("*.py"))}
    if synthetic_backend == "cuda":
        for module in ("evaluation/gpu_bbob.py", "evaluation/gpu_cec.py",
                       "evaluation/backends.py", "evaluation/asset_files.py"):
            sources[module] = file_sha(package.parent / module)
    identity = dict(schema=2, synthetic_backend=synthetic_backend,
                    seeds_sha256=file_sha(CATALOG), code=sources, assets=str(assets.resolve()),
                    lanes=lanes, checkpoints={label: dict(path=str(p.resolve()), sha256=file_sha(p))
                                               for label, p in zip(LABELS, checkpoints)})
    marker = assets/"ofm-asset-manifest.json"
    if not marker.is_file():
        raise ValueError("Expected an installed benchmark assets directory (missing ofm-asset-manifest.json)")
    identity["assets_manifest_sha256"] = file_sha(marker)
    if identity["checkpoints"][LABELS[0]]["sha256"] == identity["checkpoints"][LABELS[1]]["sha256"]:
        raise ValueError("Both labels point to identical weights")
    out.mkdir(parents=True, exist_ok=True)
    with (out/".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = out/"plan.json"
        if target.exists():
            if json.loads(target.read_text()) != identity:
                raise ValueError("Output belongs to a different evaluation; choose a new --out")
        else:
            if (out/"results").exists():
                raise ValueError("Unidentified results in output")
            write_json(target, identity)
    return identity


def batches(plan, stage):
    width = plan["lanes"][stage]
    for group in cases(load(), stage):
        for start in range(0, len(group), width):
            case = group[start]
            ident = f"{case['suite']}_D{case['dimension']}_{case['function']}_I{case['instance']}_R{start:02d}"
            yield ident, group[start:start+width]


def validate(case, row):
    if row.get("FE") != case["budget"] or not math.isfinite(row["best_raw"]):
        raise ValueError(f"Invalid endpoint or FE for {case}")
    if case["stage"] == "synthetic" and row.get("objective_backend") == "cuda_fp64":
        if (row.get("initial_fe") != 100 or row.get("gpu_fe") != row["FE"] - 100
                or row.get("diagnostic_fe") != 1 or not math.isfinite(row["cpu_winner_raw"])):
            raise ValueError(f"Inconsistent low-dimensional CUDA scoring counts or winner for {case}")
    if case["stage"] == "highdim":
        init, parents, children = (row[key] for key in ("initial_fe", "parent_fe", "child_fe"))
        if (init != 100 or parents + children + init != row["FE"] or children != 100 * row["model_calls"]
                or parents - children not in (0, 100)):
            raise ValueError(f"Inconsistent high-dimensional FE ledger for {case}")
    if case["stage"].startswith("control"):
        if not all(math.isfinite(row[k]) for k in ("mean_test_return", "std_test_return", "best_search_return")):
            raise ValueError("Nonfinite control endpoint")
        if row["search_episodes"] != 3 * case["budget"] or row["test_episodes"] != 100:
            raise ValueError("Incomplete control evaluation")
        if row["std_test_return"] < 0 or not math.isclose(row["best_search_return"], -row["best_raw"]):
            raise ValueError("Invalid control return")


def result_path(out, stage, label, ident):
    return out/"results"/stage/label/(ident+".json")


def select_wave(out, stage, wave, items):
    if not stage.startswith("control"):
        if wave != "all":
            raise ValueError("Only Control18 has timing waves")
        return items
    if wave == "all":
        return items
    if wave == "first":
        return [(i, c) for i, c in items if c[0]["repeat"] == 0]
    costs = {}
    for ident, group in items:
        case = group[0]
        if case["repeat"] == 0:
            secs = [json.loads(result_path(out,stage,label,ident).read_text())["elapsed_seconds"] for label in LABELS]
            costs[case["function"]] = sum(secs) / (2*len(group))
    return sorted(((i, c) for i, c in items if c[0]["repeat"] != 0), key=lambda item:costs[item[1][0]["function"]])


@contextmanager
def heartbeat(case_id):
    start = time.monotonic()
    finished = threading.Event()

    def report():
        while not finished.wait(60):
            print(f"[OFM] running {case_id} elapsed={time.monotonic()-start:.0f}s", flush=True)

    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    try:
        yield
    finally:
        finished.set()
        thread.join()


def run_worker(out, stage, wave, cpus):
    import torch
    from causal_population.inference import load_policy
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each evaluation worker must see exactly one allocated GPU")
    torch.set_num_threads(1)
    rank = int(os.environ.get("SLURM_PROCID", 0))
    size = int(os.environ.get("SLURM_NTASKS", 1))
    if hasattr(os, "sched_getaffinity"):
        cpus = min(cpus, len(os.sched_getaffinity(0)))
    plan = json.loads((out/"plan.json").read_text())
    assets = Path(plan["assets"])
    options = dict(assets=assets, cpus=cpus)
    if stage == "synthetic":
        # Plans written before the device scoring option used CPU objectives.
        options["synthetic_backend"] = plan.get("synthetic_backend", "cpu")
    if stage == "highdim":
        from .highdim import evaluate
    elif stage.startswith("control"):
        from .control import evaluate
    else:
        from .lowdim import evaluate
    models = {}
    items = select_wave(out, stage, wave, list(batches(plan, stage)))
    # Preferred stripe first; idle workers may steal unfinished batches. flock
    # releases on process/node failure; final files are published by rename.
    # Keep the fastest measured tasks at the front of each control stripe.
    order = items[rank::size] + [p for j,p in enumerate(items) if j % size != rank]
    print(f"[OFM] {stage}/{wave} rank={rank}/{size} cpu={cpus} batches={len(items)}", flush=True)
    for ident, group in order:
        lockfile = out/"locks"/stage/(ident+".lock")
        lockfile.parent.mkdir(parents=True, exist_ok=True)
        if all(result_path(out,stage,label,ident).exists() for label in LABELS):
            continue
        with lockfile.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            for label in LABELS:
                path = result_path(out,stage,label,ident)
                if path.exists():
                    continue
                if label not in models:
                    model, config = load_policy(plan["checkpoints"][label]["path"], device="cuda:0")
                    if (not config.model.temporal_sdpa_fp32 or config.train.amp_dtype != "bf16"
                            or config.model.population_size != 100 or config.model.model_dim != 100):
                        raise ValueError("Checkpoint does not match this paired N100 mixed-precision protocol")
                    models[label] = model
                started = time.monotonic()
                print(f"[OFM] start {ident} {label} repeats={len(group)}", flush=True)
                with heartbeat(f"{ident} {label}"):
                    rows = evaluate(models[label], group, **options)
                if len(rows) != len(group):
                    raise ValueError("Incomplete evaluator batch")
                combined = []
                for case, row in zip(group, rows):
                    validate(case,row)
                    combined.append({**row, **case, "checkpoint_id":label})
                elapsed = time.monotonic()-started
                write_json(path, dict(elapsed_seconds=elapsed, rows=combined))
                print(f"[OFM] done {ident} {label} elapsed={elapsed:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare","worker","export"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--assets", type=Path)
    p.add_argument("--pretrain-ckpt", type=Path)
    p.add_argument("--rl-ckpt", type=Path)
    p.add_argument("--lanes", type=int, default=4)
    p.add_argument("--control-lanes", type=int, default=2)
    p.add_argument("--highdim-lanes", type=int, default=2)
    p.add_argument("--synthetic-backend", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--cpus", type=int, default=12)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--wave", choices=("all","first","remaining"), default="all")
    args = p.parse_args()
    if args.command == "prepare":
        if not all((args.pretrain_ckpt,args.rl_ckpt,args.assets)):
            p.error("prepare requires both checkpoints and assets")
        lanes = dict.fromkeys(STAGES, args.lanes)
        lanes.update(control14=args.control_lanes,control4=args.control_lanes,highdim=args.highdim_lanes)
        if not all(1 <= n <= 20 for n in lanes.values()):
            p.error("Lane counts must be 1–20")
        prepare(args.out, (args.pretrain_ckpt,args.rl_ckpt), args.assets, lanes, args.synthetic_backend)
    elif args.command == "worker":
        if args.stage is None or args.cpus < 1:
            p.error("worker requires --stage and positive --cpus")
        run_worker(args.out, args.stage, args.wave, args.cpus)
    else:
        from .summary import export
        export(args.out, args.stage)


if __name__ == "__main__":
    main()
