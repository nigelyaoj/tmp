"""Compact (per repeat, per function, suite and dimension) endpoint exports."""
import csv
import json
import os
import statistics
from collections import defaultdict

from .catalog import STAGES
from .runner import LABELS, batches, result_path, validate, write_json

RUN_FIELDS = ("checkpoint_id stage suite function task dimension instance problem_id repeat seed budget FE "
              "best_raw optimum final_regret best_search_return mean_test_return std_test_return "
              "search_episodes test_episodes initial_sha256 initial_fitness_sha256 "
              "initial_population history_length initial_fe parent_fe child_fe model_calls objective_backend "
              "gpu_fe cpu_winner_raw diagnostic_fe").split()


def save_csv(path, fields, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="") as h:
        w = csv.DictWriter(h, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(temporary, path)


def summarize_function(rows):
    r = rows[0]
    metric = "mean_test_return" if r["stage"].startswith("control") else "best_raw"
    values = [x[metric] for x in rows]
    return dict(**{k:r[k] for k in ("checkpoint_id","stage","suite","function","dimension","instance","problem_id","budget")},
                repeats=len(values),metric=metric,direction="maximize" if metric=="mean_test_return" else "minimize",
                mean=statistics.mean(values), std=statistics.stdev(values) if len(values)>1 else None,
                median=statistics.median(values))


def export(out, required_stage=None):
    plan = json.loads((out/"plan.json").read_text())
    root = out/"all_summaries"
    primary = {}
    hashes = {}
    for label in LABELS:
        dest = root/label
        endpoints = []
        completed = []
        for stage in STAGES:
            finished = True
            for ident, group in batches(plan, stage):
                path = result_path(out,stage,label,ident)
                if not path.exists():
                    finished = False
                    continue
                saved = json.loads(path.read_text())["rows"]
                if len(saved) != len(group):
                    raise ValueError(f"Incomplete {path}")
                for case, row in zip(group, saved):
                    if row["checkpoint_id"] != label or any(row.get(k) != v for k,v in case.items()):
                        raise ValueError(f"Mismatched repeat identity in {path}")
                    validate(case,row)
                    if stage == "synthetic" and "synthetic_backend" in plan:
                        expected = "cuda_fp64" if plan["synthetic_backend"] == "cuda" else "cpu_reference"
                        if row.get("objective_backend") != expected:
                            raise ValueError(f"Unexpected scoring backend in {path}")
                    if row.get("optimum") is not None:
                        row["final_regret"] = row["best_raw"]-row["optimum"]
                    if case["stage"].startswith("control"):
                        row["task"] = case["function"]
                    if "initial_x_sha256" in row:
                        row.setdefault("initial_sha256", row["initial_x_sha256"])
                    row.setdefault("initial_population", 100)
                    endpoints.append(row)
            if finished:
                completed.append(stage)
        if required_stage and required_stage not in completed:
            raise RuntimeError(f"{label} missing completed {required_stage} batches")
        groups = defaultdict(list)
        for r in endpoints:
            groups[(r["suite"],r["function"],r["dimension"],r["instance"])].append(r)
        primary[label] = {k:summarize_function(v) for k,v in groups.items()}
        funcs = list(primary[label].values())
        for key, values in groups.items():
            for row in values:
                k = (*key,row["repeat"])
                marker = row.get("initial_sha256")
                if marker:
                    start = (marker, row.get("initial_fitness_sha256") if row["stage"] == "synthetic" else None)
                    if hashes.setdefault(k,start) != start:
                        raise ValueError(f"Paired checkpoints used different initial populations or fitness for {k}")
        save_csv(dest/"per_run.csv",RUN_FIELDS,endpoints)
        ff = "checkpoint_id stage suite function dimension instance problem_id budget repeats metric direction mean std median".split()
        save_csv(dest/"per_function.csv",ff,funcs)
        for by, name in [(("stage","suite"),"by_suite"),(("stage","suite","dimension"),"by_dimension")]:
            levels = defaultdict(list)
            for f in funcs:
                levels[tuple(f[k] for k in by)].append(f)
            report = []
            for key, fs in levels.items():
                report.append(dict(zip(by,key),checkpoint_id=label, functions=len(fs), runs=sum(f["repeats"] for f in fs),
                                   metric=fs[0]["metric"], direction=fs[0]["direction"]))
            save_csv(dest/(name+".csv"),["checkpoint_id",*by,"functions","runs","metric","direction"],report)
        write_json(dest/"complete.json", dict(complete=len(completed)==len(STAGES), stages=completed,runs=len(endpoints),
                                              expected_runs=12220, functions=len(funcs),expected_functions=611,
                                              checkpoint_sha256=plan["checkpoints"][label]["sha256"],
                                              seeds_sha256=plan["seeds_sha256"], lanes=plan["lanes"],
                                              code_sha256=plan["code"], synthetic_backend=plan.get("synthetic_backend", "cpu"),
                                              assets_manifest_sha256=plan["assets_manifest_sha256"],
                                              per_function_std="sample SD across repeats (ddof=1)"))
        print(f"[OFM] exported {label}: {len(endpoints)}/12220 repeat endpoints ({', '.join(completed)})",flush=True)

    comparisons = []
    for key, pre in primary[LABELS[0]].items():
        rl = primary[LABELS[1]].get(key)
        if rl and pre["repeats"] == rl["repeats"] == 20:
            comparisons.append(dict(**{k:pre[k] for k in ("stage","suite","function","dimension","instance","problem_id","budget","metric","direction")},
                                    repeats=20,pretrain_mean=pre["mean"],rl_mean=rl["mean"],rl_minus_pretrain=rl["mean"]-pre["mean"]))
    save_csv(root/"paired_by_function.csv",
             "stage suite function dimension instance problem_id budget metric direction repeats pretrain_mean rl_mean rl_minus_pretrain".split(),
             comparisons)
