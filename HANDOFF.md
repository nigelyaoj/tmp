# OFM 高维 BBOB 评测交接

更新于 2026-12-13（北京时间）。[仓库](https://github.com/nigelyaoj/tmp) · [本次结果快照 d3e8ce6](https://github.com/nigelyaoj/tmp/tree/d3e8ce643e626f3155f5d5a75a596ea5bc81c333) · [复现说明](README.md)

## 先看结论

**当前可交付的是 10000D 的 23 个函数、460 次独立运行，共 4.6 亿次搜索 FE。** 除 F15 外，每个函数均已完成 20 次，每次 100 万 FE。用户明确允许本次忽略 F15。接手时可直接分析这 23 个函数，无需等待、重启补跑或重跑其他函数。

| 想查什么 | 从哪里读 | 可以得出的结论 |
|---|---|---|
| 10000D 完成范围 | [summary.json](results/d10000/summary.json) | `complete=false`、`missing_functions=[15]` 符合这次交付范围 |
| 每个函数的效果、耗时、峰值显存 | [per_function.csv](results/d10000/per_function.csv) | 含均值、中位数、总体标准差、最小值、最大值和原始结果目录 `source` |
| 每次运行的 seed、FE、目标值 | [per_run.csv](results/d10000/per_run.csv) | 以 `(function, repeat)` 为唯一键。最终坐标见对应 `source/winners.npy` |
| 5000D 优化收益 | [对比表](results/d5000_comparison/timings.csv) · [计时说明](results/d5000_comparison/README.md) | F10 的估计加速为 30.83×。两个优化版均实测了 20 次，原版只实测了 2 次 |
| 模型、环境和原版 | [模型清单](models/manifest.json) · [运行环境](environment/runtime.json) · [原版备份](results/raw/original_backup/) | 新版 512M E1，保留了原始 checkpoint 和评测源代码 |

**不要把** `results/raw/` **下各目录的 CSV 直接拼接**。同一批运行有汇总表、逐函数副本和历史失败记录。分析时以 `results/d10000/` 为准，回查时按 `source` 定位。目标为最小化，`final_regret = max(0, best_raw - optimum)`，越小越好。不同函数量纲差异很大，优先逐函数比较。缺少的 F15 保持缺失，不填零。

## 评测协议与代码

- 只评 BBOB F1–F24，固定 instance 1。每个函数 20 个独立 repeat，编号 0–19，正式预算为每次 `100 × D` FE。保留原来的分组、随机流、修复和选择规则。5000D 使用原目录的种子表，10000D 用 [make_cases](gpu_large/run.py) 的确定性 SHA256 规则。复现时以归档中的 `config.json` 核对种子。
- 模型用 `models/checkpoint_epoch_001.pt`。磁盘中为 512,088,008 个 FP32 状态元素，推理用 BF16 autocast，目标函数与旋转用 FP64。旧版固定 FP32 的 [run.py](original/old_fp32/run.py) 仅供参考，未用于这次对比。
- 一张卡一个常驻进程，每个进程加载一次模型，依次处理分到的函数。8 卡全套调度为每卡 3 个函数，见 [调度器](run_bbob_large_suite.py)。每张卡每次处理一个函数的 20 个 repeat，推理和 BBOB 评分均合批。20 个 repeat 的状态、种子和结果彼此独立。新进程需要重新导入库、加载权重，每个新函数仍要单独构建实例和随机计划。
- [搜索循环](gpu_large/search.py) 将每个 repeat 的 100 个个体按每组 100 维优化。每次用当前最优上下文补全其他维度，先评父代，再由 OFM 提议子代并评分，对父子代稳定排序，保留前 100 个。单次评分通常为 `20 × 100 = 2000` 个完整 D 维点。种群、上下文、评分、选择和噪声计划在 CUDA 上。初始化随机数、分块上传、日志和保存结果仍需 CPU。依用户要求，MoE 专家 token counts 的 CPU 同步暂未改动。
- 10000D 每个 repeat 为 100 次初始化、500,000 次父代评分和 499,900 次子代评分，总计 1,000,000 FE。对应 5,000 次分组访问、4,999 次模型调用，最后一次只评父代。搜索前的校验和最终重评分不计入搜索预算。`visits` 显示 20 个 repeat 一起推进的分组访问数，不能按完成的 repeat 数来读。

### 版本选择

| 用途 | 入口 | 注意事项 |
|---|---|---|
| 原版计时 | [time_one_problem.py](time_one_problem.py) 的 `--modes reference --lanes 2` | 调用 [highdim_reference.py](code/ofm_benchmark/highdim_reference.py)，与原版备份哈希一致 |
| 复现 5000D F10 的两步优化 | [gpu_resident](gpu_resident/run.py) → [gpu_incremental](gpu_incremental/run.py) | 先做双合批与 GPU 驻留，再复用首层旋转。准确命令见 [README](README.md) |
| 继续做 5000D 多函数实验 | [gpu_incremental_ordered](gpu_incremental_ordered/run.py) | 包含 F3、F4、F15、F24 的有序 FP64 累加修复，使用归档原生实例 |
| 10000D | [gpu_large.run](gpu_large/run.py) 或 [8 卡调度器](run_bbob_large_suite.py) | [实例构建](gpu_large/instances.py) 和 [GPU MGS](gpu_large/rotation_mgs.py) 生成完整稠密旋转，复用有序版评分接口 |

## 实测结果与时间口径

### 5000D 仅有 F10 的成对性能对比

每次 500,000 FE。对比使用新版同一份权重。计时排除模型加载，优化版包含准备和搜索，排除最后的原生诊断。

| 版本 | 实际运行 | 折合 20 次耗时 | 相对原版 |
|---|---:|---:|---:|
| 原版 batch 2 | 2 次合计 825.247 秒 | 8,252.465 秒，按 10 倍外推 | 1× |
| 双合批、GPU 驻留 | 20 次 | 1,176.456 秒，实测 | 约 7.01× |
| 再复用首层旋转 | 20 次 | 267.714 秒，实测 | 约 30.83× |

后两版直接实测之比为 **4.39×**。将 267.714 秒乘 3 得 803.142 秒，只能用于估算 3 个耗时相近的任务。[5000D 历史 8 卡尝试](results/raw/suite_d5000_8gpu_20261211/summary.json) 中仅 F7、F12、F16、F17、F18、F21、F22、F23 完成。部分任务碰到精度或存储问题，后续中止，未取得完整 24 函数前后对比。

### 10000D 由两批任务合并

[第一批 8 卡任务](results/raw/suite_d10000_8gpu_full_20261211/summary.json) 在 13,607.826 秒（3 小时 46 分 48 秒）内完成 22 个函数，共 440 次。F1 因显存预检查退出，F15 因旋转正交性诊断退出。第二批单独补跑 F1、F15，其中 [F1 的 20 次结果](results/raw/suite_d10000_retry_20261213/problems/f01/summary.json) 已纳入交付。**没有一次连续完成 24 个函数的 8 卡总耗时。**

| 10000D 搜索阶段 | 函数及耗时，分钟 |
|---|---|
| 少于 10 分钟 | F5 6.41、F8 7.78、F1 8.22、F20 8.50、F13 9.56 |
| 10 至 20 分钟 | F6 10.09、F9 10.29、F2 10.83、F14 11.99、F19 12.17、F10 12.25、F4 13.01、F3 14.40、F22 16.87 |
| 20 至 100 分钟 | F23 34.74、F11 43.28、F21 86.04 |
| 超过 100 分钟 | F16 146.00、F24 157.90、F18 157.99、F17 160.46、F12 161.91、F7 200.33 |
| 未纳入 | F15 |

以上每项均为单卡 20 次合批的 `search_seconds`。23 个函数的中位数为 13.01 分钟，最快与最慢相差约 31 倍。单函数 `problem_wall_seconds` 另含实例初始化、校验、随机计划和收尾。模型加载另记在各自的 `gpu*_startup.json`。多卡并行的总墙钟时间由最后完成的 worker 决定。实测单进程 PyTorch 峰值已分配显存为 11.17–13.44 GiB，整卡使用量还包括驱动、缓存及其他进程。

[详细分阶段计时](results/raw/suite_d10000_8gpu_full_20261211/per_function.json) 显示，F5 的提议阶段约 351 秒，目标函数约 30 秒。F7 的提议阶段约 559 秒，目标函数约 11,394 秒。首层旋转可以复用上下文，只需更新当前 100 个坐标的贡献。经过非线性变换后，后续稠密旋转通常仍需完整计算。继续提速时，优先分析 F7、F12、F16、F17、F18、F24 的评分开销。

## 正确性证据与限制

1. [500D/1000D 的原生参考校验](results/raw/large_mgs_all24_validation/summary.json) 覆盖 2 个维度 × 24 个函数，每项 128 个点，48 项全通过。包括边界、近最优、重复点和最优值元数据。评分容差为 `1e-10 + 1e-10 × abs(reference - optimum)`，误差与容差的比值须 ≤ 1，实测最大为 0.01168。
2. [增量旋转验证](results/raw/incremental_acceleration_summary.json) 共 147 项，每项 2,000 点。普通点、边界点排序和重复点平局通过。近最优点有 10 项排序差异，完整 GPU 路径也存在这些差异。[有序累加修复复检](results/raw/gpu_incremental_ordered/validation_d5000_tmpfix/summary.json) 覆盖 5000D F3/F4/F15/F24，每函数 3 种点集，12 项全通过。
3. 5000D F10 的两种 batch 20 优化版最终坐标与原生重评分逐位相同。batch 2 与 batch 20 会改变 BF16 MoE 运算形状和舍入，可能改变后续轨迹。验证实现等价时要固定 batch、seed、FE 和权重，不能把相同 batch 的结论推广到不同 batch。
4. [10000D 的检查](gpu_large/objective.py) 在搜索前比较 2,000 个点的完整与增量评分、排序和平局，搜索后对 20 个最终解做完整变换重评分。交付的 23 个函数最终误差与容差的最大比值为 0.000713。该环节比较的是同一 GPU 实例的两种计算路径，原生参考入口的维度上限仍是 5000D。
5. F1 已修正过于保守的显存预检查。F15 的 [独立 CPU MGS 参考](results/raw/rotation_d10000_f15_reference/summary.json) 显示 1 亿个矩阵元素逐位相同。正交性探针误差为 `1.4244e-9`，仅对 D=10000、seed=1010015 使用 `1.5e-9` 诊断阈值。目标函数评分容差保持原值。此前试用的 Householder QR 未通过敏感函数验证，不能直接替换有序 MGS。

## 接手时怎么操作

### 只分析已有结果

直接打开本文顶部的两份 CSV 即可，不需要 GPU 或模型。用下列命令可以只取 Git 文件，跳过约 2.1 GB 的 LFS 对象。命令从一个新目录开始执行。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/nigelyaoj/tmp.git ofm-bbob
cd ofm-bbob
python3 - <<'PY'
import csv
from collections import Counter
from pathlib import Path

rows = list(csv.DictReader(Path("results/d10000/per_run.csv").open()))
keys = {(int(r["function"]), int(r["repeat"])) for r in rows}
expected = {(f, i) for f in range(1, 25) if f != 15 for i in range(20)}
assert keys == expected and len(rows) == len(keys)
assert all(int(r["instance"]) == 1 and int(r["dimension"]) == 10000 for r in rows)
assert all(int(r["FE"]) == int(r["budget"]) == 1_000_000 for r in rows)
print(len(Counter(r["function"] for r in rows)), len(rows), sum(int(r["FE"]) for r in rows))
PY
```

本次快照应输出 `23 460 460000000`。如果后续有人更新结果，以 [d3e8ce6 快照](https://github.com/nigelyaoj/tmp/tree/d3e8ce643e626f3155f5d5a75a596ea5bc81c333/results/d10000) 为本次核对基准。

### 在另一台 GPU 机器复现

在仓库根目录执行。原环境为 Linux x86_64、Python 3.11.5、PyTorch 2.6.0+cu124、Triton 3.2.0、8×RTX A6000 48GB。需要可用的 NVIDIA 驱动和 g++。跨 GPU 架构运行原生参考时，准备匹配的 CUDA 工具链和 `nvcc`，让代码重编译原生库。先用 `nvidia-smi` 确认可用卡，将示例中的卡号换为实际分配的设备。

```bash
git lfs install --local
git lfs pull
python3 scripts/verify_bundle.py --model
bash environment/bootstrap.sh
source .venv/bin/activate
source environment/activate.sh
python scripts/check_environment.py
nvidia-smi
```

模型 SHA256 为 `4040cad30cf3e645d17a1aa3ecd0c2757d453fb8f21677aefe833d0d0582e057`。仓库包含精确版本和重建脚本。原机的 cuDNN 实装 9.8.0.87，PyTorch 包声明 9.1.0.70，见 [依赖差异](environment/dependency_deviations.json)。已在原环境从发布目录跑通 5000D F10 和 10000D F1 各 20 次短预算，见 [试跑记录](environment/verification/)。尚未验证全新机器从零安装的全过程。

`verify_bundle.py` 会根据归档重建汇总文件。当前快照只执行 `--model`。额外加 `--require-complete` 会要求全部 480 条，当前预期会因 F15 缺失而退出。请把新实验写入 `runs/` 下的新目录，保留 `results/raw/` 的历史证据。

```bash
# 第一步，在可用的单卡上检查模型、推理、评分及最终重评分。
CUDA_VISIBLE_DEVICES=0 python -m gpu_large.run \
  --checkpoint "$PWD/models/checkpoint_epoch_001.pt" \
  --out runs/handoff_smoke --dimension 10000 --functions 1 \
  --repeats 20 --budget 2400

# 第二步，换硬件、改公式或改旋转后，重跑两个维度的原生对照。
CUDA_VISIBLE_DEVICES=0 python -m gpu_large.validate \
  --assets "$PWD/assets" --out runs/handoff_validation --dimensions 500 1000
```

检查 `runs/handoff_smoke/problems/f01/summary.json` 中 `physical_search_evaluations=48000` 和 `final_check_max_error_over_tolerance <= 1`。再检查 `runs/handoff_validation/summary.json` 中 `passed=true` 且 `checks` 数为 48。短预算验证不能作为正式成绩。

如要在新机器测试旋转开销，可在同一张卡上短跑 F10 和 F7。下例使用同一个进程常驻模型，按函数分别输出初始化与搜索耗时。

```bash
CUDA_VISIBLE_DEVICES=0 python -m gpu_large.run \
  --checkpoint "$PWD/models/checkpoint_epoch_001.pt" \
  --out runs/handoff_rotation --dimension 10000 --functions 10 7 \
  --repeats 20 --budget 2400
```

需要独立测量 8 卡全套墙钟时间时，按 [README 的 10000D 全套复现步骤](README.md) 使用 `run_bbob_large_suite.py`，传入刚通过的验证 JSON、绝对 checkpoint 路径和新输出目录。该调度器默认覆盖 **全部 24 个函数，包括 F15**。只做选定函数时用 `gpu_large.run --functions ...`。两种入口的输出格式不同，单进程运行查看 `problems/fXX/summary.json`，调度器运行另有顶层 `summary.json`。

### 在 bmi5 查看原任务

以下是原机路径，仅供已有访问权限的接手人使用。GitHub 的归档是静态快照，后台任务进展不会自动写回仓库。

```bash
exp=/home/yichenli/scaling/code/metabbo_experiments_20261126/experiments/ofm_highdim_acceleration_20261210
base="$exp/results/suite_d10000_8gpu_full_20261211"
retry="$exp/results/suite_d10000_retry_20261213"
python3 "$exp/inspect_large_suite.py" "$retry"
tail -n 3 "$retry/gpu1_worker.log"
```

- 原机发布仓库为 `/home/yichenli/scaling/releases/ofm-bbob-git-20261213`。使用原环境时，Python 位于 `/home/yichenli/scaling/envs/metabbo-base-20261126-py11/bin/python`。从发布目录加载 `environment/activate.sh` 后可直接使用仓库内模型。
- **2026-12-13 13:03（北京时间）**，F1 已结束，F15 补跑进度为 2,500/5,000 次分组访问，搜索已用 5,661.9 秒。这是一次进度采样。用户已允许忽略 F15，不用为此次交付重复启动任务。
- 若后续要求补齐，先查 `$retry/summary.json`、`$retry/combined/summary.json` 和 `$retry/problems/f15/summary.json`。合并状态须为 `complete=true`，共 24 个函数、480 个不同的函数与 repeat 组合、4.8 亿 FE，且各函数的最终重评分均通过。已有补跑调度器会在两个 worker 退出后尝试在原机合并。不要直接重启 `complete_large_suite.py`，该脚本会同时重跑 F1 和 F15。
- 若原任务已明确失败且用户需要 F15，再单独用 `gpu_large.run` 指定 `--dimension 10000 --functions 15 --repeats 20 --budget 1000000`，使用新输出目录。每 50 次访问写出的 `history.json` 仅记录进度，未保存可恢复的优化器状态。单函数中断需要从该函数开头重跑。
- [发布汇总脚本](scripts/summarize_release.py) 按目录固定读取 F1/F15 的补跑结果和其余 22 个函数的首批结果。它不会自动发现 `runs/` 下的新任务。后续发布须先核对并同步新的原始数据和来源，再重建汇总、运行 `python3 scripts/verify_bundle.py --model --require-complete` 并刷新 `release_manifest.json`。保留原提交作为 23 函数快照。
- 原机曾出现共享盘小文件读取慢、系统 `/tmp` 空间耗尽。新作业先检查临时目录、磁盘和可用显存。区分 Python 导入、模型加载、实例构造、随机计划和搜索阶段，避免把初始化等待当作搜索耗时。

## 尚未完成的扩展

**50000D 没有实测成绩。** 当前入口只接受 100 的整数倍且最高 10000D。此前对 H20 或 A800 的时长讨论均为规划估算。若继续扩维，先解决显存和初始化，再讨论正式预算。

50000D 单张稠密 FP64 矩阵为 20 GB，两张合计 40 GB。若直接沿用 20 repeat、每次 500 万 FE 的完整噪声计划，还会占约 40 GB。模型、激活、种群、旋转构造临时空间另计。按现有单卡实现，不能把 8 张卡的容量当成单卡可直接使用的显存。

建议先按访问分块生成并预取噪声，保持原 seed 和调用顺序，再缩短中间矩阵的存活时间。在 500D/1000D 通过原生对照后，用 10000D 的轻、重函数检查轨迹、峰值显存和计时。若进入 50000D 阶段，遵循之前的约定，先用短预算跑通 24 个函数并实测，再决定正式预算。
