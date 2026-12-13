"""Build relocatable result tables and an audited completeness report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def read_json(path: Path) -> object:
    return json.loads(path.read_text())


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_d10000(root: Path) -> None:
    raw = root / "results/raw"
    original = raw / "suite_d10000_8gpu_full_20261211"
    retry = raw / "suite_d10000_retry_20261213"
    per_run: list[dict] = []
    per_function: list[dict] = []
    missing: list[int] = []
    for function in range(1, 25):
        directory = (retry if function in (1, 15) else original) / "problems" / f"f{function:02}"
        if not (directory / "summary.json").is_file():
            missing.append(function)
            continue
        summary = read_json(directory / "summary.json")
        rows = read_json(directory / "per_run.json")
        config = read_json(directory / "config.json")
        if len(rows) != 20 or {r["repeat"] for r in rows} != set(range(20)):
            raise ValueError(f"F{function}: expected 20 unique repeats")
        if not 0 <= summary["final_check_max_error_over_tolerance"] <= 1:
            raise ValueError(f"F{function}: final full-transform check failed")
        expected = {c["repeat"]: c for c in config["cases"]}
        for row in rows:
            for key in ("function", "repeat", "dimension", "instance", "budget", "seed"):
                if row[key] != expected[row["repeat"]][key]:
                    raise ValueError(f"F{function}: inconsistent {key}")
            material = f"metabbo-highdim-20261108-seeds-v1/bbob/{function}/10000/{row['repeat']}".encode()
            seed = int.from_bytes(hashlib.sha256(material).digest()[:4], "big")
            if (row["function"] != function or row["seed"] != seed or row["dimension"] != 10000 or row["instance"] != 1
                    or row["FE"] != 1000000 or row["budget"] != 1000000
                    or row["initial_fe"] + row["parent_fe"] + row["child_fe"] != row["FE"]
                    or not all(math.isfinite(row[k]) for k in ("best_raw", "full_transform_raw", "final_regret"))):
                raise ValueError(f"F{function}: invalid seed, budget, or numerical result")
            tolerance = 1e-10 + 1e-10 * abs(row["full_transform_raw"] - row["optimum"])
            if abs(row["best_raw"] - row["full_transform_raw"]) > tolerance:
                raise ValueError(f"F{function}: individual final rescore failed")
        regrets = [row["final_regret"] for row in rows]
        if not math.isclose(statistics.mean(regrets), summary["mean_regret"], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"F{function}: mean regret mismatch")
        per_run.extend(rows)
        per_function.append({
            "function": function, "dimension": 10000, "instance": 1, "repeats": 20,
            "budget_per_repeat": 1000000, "search_seconds": summary["search_seconds"],
            "initialization_seconds": summary["initialization_seconds"],
            "qualification_seconds": summary["qualification_seconds"],
            "random_plan_seconds": summary["random_plan_seconds"],
            "problem_wall_seconds": summary["problem_wall_seconds"],
            "mean_regret": statistics.mean(regrets), "median_regret": statistics.median(regrets),
            "std_regret_population": statistics.pstdev(regrets),
            "min_regret": min(regrets), "max_regret": max(regrets),
            "peak_allocated_gib": summary["peak_allocated_gib"],
            "final_error_over_tolerance": summary["final_check_max_error_over_tolerance"],
            "source": directory.relative_to(root).as_posix(),
        })
    out = root / "results/d10000"
    write_json(out / "per_function.json", per_function)
    write_csv(out / "per_function.csv", per_function)
    write_json(out / "per_run.json", per_run)
    write_csv(out / "per_run.csv", per_run)
    original_summary = read_json(original / "summary.json")
    summary = {
        "complete": not missing,
        "completed_functions": len(per_function), "completed_repeats": len(per_run),
        "missing_functions": missing, "search_evaluations": sum(row["FE"] for row in per_run),
        "expected_search_evaluations": 480000000, "dimension": 10000, "instance": 1,
        "original_attempt_wall_seconds": original_summary["wall_seconds"],
        "original_attempt_completed_functions": original_summary["completed_functions"],
        "single_uninterrupted_24_function_wall_seconds": None,
        "timing_note": "Results combine the original 8-GPU attempt and F1/F15 retries. The original wall time is not a complete 24-function measurement.",
    }
    if (retry / "summary.json").is_file():
        summary["retry_wall_seconds"] = read_json(retry / "summary.json")["retry_wall_seconds"]
    write_json(out / "summary.json", summary)
    text = ["# 10000D BBOB 结果", "",
            f"已完成 **{len(per_function)}/24 个函数、{len(per_run)}/480 个 repeat**。缺失：{missing or '无'}。",
            "", "配置：instance=1；每函数 20 次；每次 1,000,000 FE；BF16 512M E1；RTX A6000 48GB。",
            "", "结果合并了原始 8 卡任务与 F1/F15 补跑。原任务耗时 13,607.826 秒，但当时只有 22 个函数完成，不能称为完整 24 个函数的总耗时。",
            "", "下表搜索耗时包含该函数全部 20 次合批 repeat；不含模型加载、函数初始化、随机计划准备或最终诊断。逐函数完整计时与统计见 CSV。",
            "", "| 函数 | 搜索耗时（分钟） | 平均 regret | 峰值 allocated 显存（GiB） |",
            "|---|---:|---:|---:|"]
    for row in per_function:
        text.append(f"| F{row['function']} | {row['search_seconds']/60:.2f} | {row['mean_regret']:.8g} | {row['peak_allocated_gib']:.2f} |")
    text += ["", "原始结果和 source 快照均保留。F1 补跑修复保守显存预检查；F15 补跑修复特定旋转矩阵的正交性诊断阈值。",
             "F15 的 10000×10000 矩阵已与独立 CPU 参考逐元素验证 bitwise 相同；没有放宽目标函数误差阈值。",
             "误差标准为 `1e-10 + 1e-10 * abs(reference - optimum)`。10000D 最终检查比较增量路径与完整旋转路径；500D/1000D 全 24 函数另有原生参考校验，二者证据范围不同。", ""]
    (out / "README.md").write_text("\n".join(text))


def build_comparison(root: Path) -> None:
    raw = root / "results/raw"
    source = read_json(raw / "incremental_acceleration_summary.json")
    row = next(r for r in source["rows"] if r["dimension"] == 5000)
    baseline = read_json(raw / "baseline_d5000_r2/reference.json")
    resident = read_json(raw / "gpu_resident/bench_d5000/summary.json")
    incremental = read_json(raw / "gpu_incremental/bench_d5000/summary.json")
    checks = ((baseline["seconds"] * 10, row["original_20_seconds"]),
              (resident["end_to_end_seconds"], row["resident_20_seconds"]),
              (incremental["end_to_end_seconds"], row["incremental_20_seconds"]))
    if not all(math.isclose(a, b, rel_tol=1e-12) for a, b in checks):
        raise ValueError("5000D comparison differs from source measurements")
    rows = [
        {"variant": "original", "measured_repeats": 2, "seconds_measured": baseline["seconds"],
         "seconds_for_20": row["original_20_seconds"], "extrapolated": True, "speedup": 1.0},
        {"variant": "gpu_resident_batch20", "measured_repeats": 20,
         "seconds_measured": row["resident_20_seconds"], "seconds_for_20": row["resident_20_seconds"],
         "extrapolated": False, "speedup": row["original_20_seconds"]/row["resident_20_seconds"]},
        {"variant": "gpu_incremental_batch20", "measured_repeats": 20,
         "seconds_measured": row["incremental_20_seconds"], "seconds_for_20": row["incremental_20_seconds"],
         "extrapolated": False, "speedup": row["total_speedup"]},
    ]
    out = root / "results/d5000_comparison"
    write_csv(out / "timings.csv", rows)
    write_json(out / "summary.json", {
        "dimension": 5000, "function": 10, "instance": 1, "budget_per_repeat": 500000,
        "rows": rows, "three_similar_problems_estimate_seconds": row["incremental_three_problems_seconds"],
        "timing_scope": source["timing_scope"], "original_vs_batch20_bitwise_claimed": False,
        "resident_vs_incremental_winners_bitwise_equal": row["winner_coordinates_bitwise_equal"],
        "resident_vs_incremental_native_rescores_exact": row["native_rescores_exact"],
        "full_24_function_before_after_available": False,
    })
    text = """# 5000D 加速前后对比

这里比较 **F10、instance=1、每次 500,000 FE**，不是完整 24 函数的加速比。模型均为新版 BF16 512M E1。

| 版本 | 20 repeat 耗时 | 数据性质 | 相对原版 |
|---|---:|---|---:|
| 原版 | 8,252.465 秒（137.54 分钟） | 实测 2 次 825.247 秒，再乘 10 | 1× |
| 模型和函数合批、数据驻留 GPU | 1,176.456 秒（19.61 分钟） | 完整 20 次实测 | 7.01× |
| 再加首层旋转上下文复用 | 267.714 秒（4.46 分钟） | 完整 20 次实测 | 30.83× |

后两项均含准备和搜索，不含模型加载及最终原生诊断；原版记录为原评测入口执行时间。缓存状态和并行负载会影响复现耗时。

`267.714 × 3 = 803.142 秒`（13.39 分钟）仅为 3 个相近计算成本问题的估计，不能推广到任意 3 个函数或完整 24 函数。

在相同 batch=20 下，GPU 驻留版与增量旋转版的最终坐标及原生重评分均逐位一致。原版 batch=2 与 batch=20 的 BF16 MoE 推理不保证逐位一致，不能将上述相同 batch 的结论套到二者之间。

`results/raw/suite_d5000_8gpu_20261211` 是历史未完成的 24 函数尝试，包含失败与后续修复的证据，不是完整通过结果。全部验证范围见主 README。
"""
    (out / "README.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    build_d10000(args.repo.resolve())
    build_comparison(args.repo.resolve())
    print((args.repo / "results/d10000/summary.json").read_text())


if __name__ == "__main__":
    main()
