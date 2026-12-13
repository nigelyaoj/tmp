"""Stage the explicitly selected OFM artifacts; never copy credentials or caches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil


def copy_tree(source: Path, destination: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(source)
    if source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return
    destination.mkdir(parents=True, exist_ok=True)
    for entry in sorted(source.iterdir()):
        if entry.is_symlink():
            raise ValueError(f"Unexpected symlink: {entry}")
        if (entry.name.startswith("._") or entry.name in {"__pycache__", ".git", "native_build",
                "preexisting_gpu_jobs.json", "gpu_inventory.json", "pids.json"}
                or entry.suffix in {".pyc", ".lock", ".tmp", ".pid"}):
            continue
        copy_tree(entry, destination / entry.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    repo, experiment = args.repo, args.experiment
    copy_tree(experiment / "code", repo / "code")
    packages = ("gpu_resident", "gpu_incremental", "gpu_incremental_ordered", "gpu_large")
    for name in packages:
        for path in sorted((experiment / name).iterdir()):
            if path.is_file() and (path.suffix in {".py", ".cpp", ".md", ".IOH"}):
                copy_tree(path, repo / name / path.name)
        for path in sorted((experiment / name).iterdir()):
            if path.name.startswith(("bench_d", "validation", "qualification", "ordering_validation", "state_validation")):
                copy_tree(path, repo / "results/raw" / name / path.name)
        for filename in ("gpu_telemetry.csv", "expert_diagnosis.json", "operator_diagnosis.json"):
            if (experiment / name / filename).is_file():
                copy_tree(experiment / name / filename, repo / "results/raw" / name / filename)
    scripts = ("run_bbob_large_suite.py", "run_bbob_persistent.py", "run_bbob_suite.py",
               "complete_large_suite.py", "inspect_large_suite.py", "inspect_bbob_suite.py",
               "time_one_problem.py", "check_large_rotation.py")
    for name in scripts:
        source = experiment / name
        if not source.exists():
            source = args.supplement / name
        copy_tree(source, repo / name)
    selected = ("large_mgs_all24_validation", "large_noise_plan_validation.json",
                "rotation_d10000_f15_reference", "suite_d10000_8gpu_full_20261211",
                "suite_d10000_retry_20261213", "suite_d5000_8gpu_20261211",
                "gpu_acceleration_summary.json", "gpu_acceleration_timings.csv",
                "incremental_acceleration_summary.json", "incremental_acceleration_timings.csv")
    for name in selected:
        copy_tree(experiment / "results" / name, repo / "results/raw" / name)
    strip_scheduler_metadata(repo)
    copy_tree(args.supplement / "results", repo / "results/raw")
    vendor = Path("experiments/highdim_gpu/vendor")
    for relative in ("gpu", "random_am_portable/benchmark"):
        copy_tree(args.assets / vendor / relative, repo / "assets" / vendor / relative)
    for filename in ("run.py", "README.md", "protocol.py", "partition.py", "selection.py", "am.py",
                     "grouped_moe.py", "am_model_config.json", "trajectory_bbob.py"):
        copy_tree(args.assets / vendor / "random_am_portable" / filename,
                  repo / "original/old_fp32" / filename)
    checkpoint = repo / "models/checkpoint_epoch_001.pt"
    if not checkpoint.exists():
        copy_tree(args.checkpoint, checkpoint)
    print(json.dumps({"repo": str(repo), "model_bytes": checkpoint.stat().st_size}))


def strip_scheduler_metadata(repo: Path) -> None:
    """Leave other workloads and physical GPU identifiers out of the publication copy."""
    for suite in (repo / "results/raw").glob("suite_*"):
        for name in ("preexisting_gpu_jobs.json", "gpu_inventory.json", "pids.json", "scheduler.pid"):
            (suite / name).unlink(missing_ok=True)
        config = suite / "config.json"
        if config.is_file():
            data = json.loads(config.read_text())
            if "preexisting_gpu_processes" in data:
                data.pop("preexisting_gpu_processes")
                config.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
