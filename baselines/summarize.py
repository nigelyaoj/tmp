"""Validate the expected coverage and export a compact handoff from the raw comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

from baseline_gpu import METHODS


@dataclass(frozen=True)
class Suite:
    key: str
    path: Path
    functions: tuple[int, ...]
    repeats: int
    budget: int


RATIOS = ("max_replay_error_ratio", "max_trajectory_score_error_ratio", "endpoint_error_ratio",
          "full_rescore_error_ratio")


def load_rows(suite: Suite, *, diagnostic: bool = False) -> list[dict]:
    rows = []
    for d in (500, 1000):
        for f in suite.functions:
            for method in METHODS:
                path = suite.path / f"d{d}_f{f:02}_{method}.json"
                batch = json.loads(path.read_text())
                if [r["seed"] for r in batch] != list(range(1, suite.repeats+1)):
                    raise ValueError(f"Unexpected seed set in {path}")
                for r in batch:
                    if (r["dimension"], r["function"], r["method"], r["FE"], r["batch_size"]) != (
                            d, f, method, suite.budget, suite.repeats):
                        raise ValueError(f"Inconsistent labels in {path}")
                    if any(not math.isfinite(x) for x in r.values() if isinstance(x, float)):
                        raise ValueError(f"Non-finite row in {path}")
                    passed = (r["same_best_fe"] and r["same_plan_and_ledger"]
                              and r["max_coordinate_error"] <= 1e-8
                              and all(0 <= r[key] <= 1 for key in RATIOS))
                    if diagnostic:
                        if passed:
                            continue
                        r.update(passed=False, scoring="cuda_fp64")
                    elif not (passed and r["passed"]):
                        raise ValueError(f"Failed comparison in {path}, seed {r['seed']}")
                    rows.append(dict(suite=suite.key, **r))
    return rows


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> dict:
    return dict(comparisons=len(rows), passed=sum(r["passed"] for r in rows),
                search_fe=sum(r["FE"] for r in rows), scoring=dict(Counter(r["scoring"] for r in rows)),
                maxima={k:max(r[k] for r in rows) for k in (*RATIOS, "max_coordinate_error")})


def timing(rows: list[dict], cli: Path) -> list[dict]:
    """Compare sequential reference runs with the separately timed normal CLI invocation."""
    summary = json.loads((cli / "summary.json").read_text())
    if not summary["complete"] or summary["runs"] != len(rows):
        raise ValueError("Incomplete normal CLI run")
    result = []
    for d in (500, 1000):
        for m in METHODS:
            case = cli / f"d{d}/f10" / m
            report = json.loads((case / "summary.json").read_text())
            actual = json.loads((case / "per_run.json").read_text())
            expected = [r for r in rows if r["method"] == m and r["dimension"] == d]
            if len(actual) != len(expected) or report["physical_search_fe"] != 20*837:
                raise ValueError(f"CLI counts differ for {case}")
            worst = 0.
            for a, b in zip(actual, expected):
                if (a["seed"], a["FE"], a["instance"], a["function"], a["method"], a["dimension"]) != (
                        b["seed"], b["FE"], 1, 10, m, d):
                    raise ValueError(f"CLI metadata differs for {case}")
                ratio = abs(a["best_raw"]-b["original_best"])/(1e-10+1e-10*abs(b["original_best"]-a["optimum"]))
                if not 0 <= ratio <= 1:
                    raise ValueError(f"CLI endpoint differs for {case}")
                worst = max(worst, ratio)
            native = sum(r["original_seconds"] for r in expected)
            elapsed = report["search_seconds"]
            result.append(dict(dimension=d, method=m, function=10, seeds=20, FE=837,
                               reference_audit_seconds=native, cli_search_seconds=elapsed,
                               observed_ratio=native/elapsed, cli_max_endpoint_error_ratio=worst,
                               peak_torch_allocated_gib=report["peak_torch_allocated_gib"]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "cycle", "twenty", "cli", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, help="Optional earlier GPU-only grid")
    args = parser.parse_args()
    suites = (Suite("grid", args.grid, tuple(range(1,25)), 2, 837),
              Suite("cycle", args.cycle, (1,), 2, 4437),
              Suite("twenty", args.twenty, (10,), 20, 837))
    data = {s.key:load_rows(s) for s in suites}
    speed = timing(data["twenty"], args.cli)
    rows = [r for group in data.values() for r in group]
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    report = dict(instance=1, suite="BBOB", group_size=100, group_budget=400,
                  full_budget=False, suites={k:summarize(v) for k,v in data.items()},
                  total=summarize(rows))
    if args.diagnostic:
        failed = load_rows(Suite("initial_gpu_only", args.diagnostic, tuple(range(1,25)), 2, 837),
                           diagnostic=True)
        report["initial_failed_under_final_criteria"] = len(failed)
        if failed:
            save_csv(out/"initial_gpu_only_failures.csv", failed)
    save_csv(out/"comparisons.csv", rows)
    save_csv(out/"f10_timing.csv", speed)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["total"]))


if __name__ == "__main__":
    main()
