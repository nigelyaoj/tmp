# 交接文档 2 · 六个随机分组 baseline 的 BBOB 评测

截至 2026-12-14，六个方法已经在 bmi5 的 RTX A6000 上完成 500D、1000D 的短预算复核。**840 条对照全部通过**。两个维度的 24 函数 × 20 次 × 每次 100 × D FE 正式评测尚未执行。本文用 D 表示维数，每次运行的正式预算为 100 × D 次目标函数调用。上一份 [OFM 交接](../HANDOFF.md) 和原结果保留。

## 先看哪些文件

| 内容 | 位置 |
|---|---|
| 加速评测、策略、精度分支、复核 | [baseline_gpu/](baseline_gpu/) |
| 原始随机分组与 6 个入口，逐文件保留 | [original/](original/) |
| 权重文件、源相对路径、字节数、SHA-256 | [models/manifest.json](models/manifest.json) |
| 冻结推理依赖与打包脚本 | [vendor/](vendor/) 和 [stage_sources.py](stage_sources.py) |
| 复核总览、逐种子明细 | [summary.json](results/summary.json) 和 [comparisons.csv](results/comparisons.csv) |
| F10 计时、正常入口的配置与结果 | [f10_timing.csv](results/f10_timing.csv) 和 [f10_cli/](results/f10_cli/) |
| F1 完整预算 POM 单种子运行 | [f1_full_pom/](results/f1_full_pom/) |

本目录统一管理六个方法。保留整个仓库的相对目录结构，加速入口共享根目录的 `gpu_large/`、`gpu_incremental_ordered/` 和 `code/`。无需加载 OFM 权重。

| 方法 | 命令行名称 | models/ 下的文件 | 当前推理方式 |
|---|---|---|---|
| POM | pom | pom_original.pt | FP64 GPU 合批，CPU 按原顺序采样 |
| MetaDistill-POM | metadistill_pom | pom.pt | FP64 GPU 合批，CPU 按原顺序采样 |
| LDE | lde | lde_policy_gradient.pt | CPU 批量 LSTM、每个种子独立变异，种群 200 |
| EvoTF | evotf | 2024_03_SNES_small.pkl | JAX CPU FP32，各自维护 100 步上下文 |
| GLEET | gleet | GLEET.pkl | 原 CPU actor 和群体状态，合并评分请求 |
| RLEPSO | rlepso | RLEPSO.pkl | 原 CPU actor，C++ 计算邻居选择，保留重启请求 |

原始输入在 bmi5 的 `/home/yichenli/scaling/code/` 下。脚本来自 `baseline_random_grouping_20261213/`。权重清单中的源路径相对 `metabbo_experiments_20261126/experiments/highdim_gpu/production/bmi5/runtime/legacy/src/`，原适配器来自 `metabbo_experiments_20261126/sources/workstation/highdim_20261108/`。打包脚本只用于从原归档重新提取依赖，日常运行不需要调用。vendor 裁掉训练入口和未用算法导入，将 checkpoint 路径指向本地文件。pkl 和 pt 只加载受信任的来源，启动时按清单校验。

## 换机运行

建议 Linux x86-64、Python 3.11、支持 CUDA 12.4 的 PyTorch 2.6.0、g++ 和 Git LFS。实测使用 bmi5 现有 Python 3.11.5 环境与独立安装的 greenlet。以下为新环境安装步骤，尚未在另一台空白机器重装验证。先进入仓库根目录。

```bash
git lfs install --local
git lfs pull --include="baselines/models/*"
bash environment/bootstrap.sh
source .venv/bin/activate
python -m pip install --no-deps -r baselines/requirements-extra.txt
source environment/activate.sh
export JAX_PLATFORMS=cpu
cd baselines
export CUDA_VISIBLE_DEVICES=0
python -m baseline_gpu.run --dimensions 500 1000 --functions 10 --budget 837 --out runs/f10_check
```

已有环境可跳过创建步骤。bmi5 本次使用 `/home/yichenli/scaling/envs/metabbo-base-20261126-py11/bin/python`，并在 source 前把 `/home/yichenli/scaling/code/baseline_gpu_20261214/local_deps` 加入 PYTHONPATH。若 /tmp 空间紧张，在 source 前把 OFM_TMPDIR 设到可写磁盘。JAX CPU 线程较多，实测每进程用 taskset 限定 8 个允许的 CPU 核心。每个进程看到一张卡，同一进程复用权重和已初始化的问题。进程重启会重新导入依赖。

正式评测从 baselines/ 执行。下例第一条跑六个方法和两个维度的全量组合，第二条示范单独指定函数、方法和种子。不同进程必须使用不同输出目录。

```bash
python -m baseline_gpu.run --dimensions 500 1000 --out runs/all
python -m baseline_gpu.run --dimensions 500 --methods pom --functions 1 --seeds 1 --out runs/pom_f1
```

- 默认 F1–F24、instance 1、seeds 1–20、每个 repeat 独立计 100 × D FE。可用 `--budget` 覆盖每次的 FE。只支持整百维的等长分组，当前复核范围仅 500D 和 1000D。
- 先采样 100 个全维点。初始化、分组、优化器使用各自的 SeedSequence 子流。每轮重排维度，分组后按原规则排序。每组 100 维、400 FE，访问时重置策略状态，整组固定其余坐标，在组末严格改进才替换。末批只计有效前缀。
- 默认将同一函数的重复请求合并到 GPU，以 FP64 评分。在支持的函数上缓存当前上下文的首层旋转，只乘活跃维度的增量。每个组重新计算基准，最终用完整变换复算最优点，复算不占搜索预算。可用 `--full-rotation` 关闭增量路径。
- `config.json` 记录模型和代码哈希。每个维度、函数、方法写入独立目录，含 `progress.json`、`history.json`、`per_run.json`、`winners.npy`、`summary.json`。顶层 `per_run.csv`、`per_function.csv` 和 `summary.json` 汇总。用完全相同的命令恢复，已完成项跳过，未完成项重跑。配置或代码有变化时换目录。

## 精度与稳定性

按最终标准检查最初全 GPU 评分方案时，[24 条轨迹](results/initial_gpu_only_failures.csv) 超过阈值。相同候选点的评分误差在容差内，微小差异仍会影响下一代动作。以下 6 个方法与函数组合保留原 CPU 单样本策略计算及 IOH 评分。每个函数对应 2 个维度、每个维度 2 个种子，合计 24 条。结果列 scoring 会写明 `ioh_cpu` 或 `cuda_fp64`。

| 方法 | 使用 IOH CPU 的函数 |
|---|---|
| POM | F16、F19、F23 |
| MetaDistill-POM | F19、F23 |
| LDE | F19 |

EvoTF 保留原 100 步上下文。试过缩短到 4 步，候选坐标出现约 1.5 × 10⁻⁶ 的差异，未采用。早期混合运行曾在 JAX device_get 处崩溃。当前关闭 JAX CPU 异步调度并显式复制 fitness，重新执行两维度对照和 20 次入口测试都完成。没有验证 JAX CUDA 模式。大维度的 CPU IOH 初始化、内存以及长轨迹误差需要另测。

## 已做的复核

| 项目 | 范围 | 每次 FE | 通过 |
|---|---|---:|---:|
| grid | 六方法 × 两维度 × 24 函数 × 种子 1、2 | 837 | 576/576 |
| cycle | 六方法 × 两维度 × F1 × 种子 1、2 | 4,437 | 24/24 |
| twenty | 六方法 × 两维度 × F10 × 种子 1–20 | 837 | 240/240 |

三组检查共计 840 条对照，其中 F10 前两个种子也在 grid 中出现。837 FE 覆盖初始化、完整组和截断组。4,437 FE 跨过两种维度的重新分组边界。原始轨迹使用 bmi5 原归档与 IOH 0.3.22 独立生成。另外在 500D F1、seed 1、837 FE 验证了打包适配器，六种方法的原始轨迹哈希与归档一致。

逐批检查初始点、分组、子种子、请求长度、FE 账本、最佳点出现的 FE，并分别验证原点重放和独立搜索轨迹。分数容差为 `1e-10 + 1e-10 × abs(reference - fopt)`。误差与容差之比不超过 1 即通过。840 条中同点重放最大比值 0.0482，搜索轨迹最大比值 0.6041，终值最大比值 0.1241，最大坐标绝对误差 2.76 × 10⁻¹⁰ 以内，阈值 10⁻⁸。短预算检查无法保证所有长轨迹逐点一致。

### 另测 F1 完整预算

POM、种子 1 在 500D 完成 50,000 FE，加速入口搜索用时 1.48 秒。在 1000D 完成 100,000 FE，用时 2.10 秒。两条另外与原版完整轨迹对照，均通过，详见 [500D](results/f1_full_pom/d500_f01_pom.json) 和 [1000D](results/f1_full_pom/d1000_f01_pom.json)。重新执行相同命令后，两个已完成项的最优点、历史、逐次记录和汇总文件共 8 份的 SHA-256 均未变化。

```bash
python -m baseline_gpu.run --dimensions 500 1000 --functions 1 --methods pom --seeds 1 --out runs/f1_full_pom
for d in 500 1000; do
  python reference_audit.py --bundled --dimensions "$d" --functions 1 --methods pom --seeds 1 --budget "$((100*d))" --out runs/ref_pom
  python -m baseline_gpu.validate --dimensions "$d" --functions 1 --methods pom --seeds 1 --budget "$((100*d))" --traces runs/ref_pom --out runs/check_pom
done
```

## F10 搜索耗时

每格表示 20 个种子各 837 FE 的总秒数。原脚本顺序执行，含轨迹采集和原始记账。加速版使用正常入口，单卡合批。两者都排除问题构造，首个方法会承担冷启动开销，CPU 负载也会波动。这是一次运行的参考数据，只适用于该预算和函数。

| 方法 | 500D 原版 | 500D 加速 | 1000D 原版 | 1000D 加速 |
|---|---:|---:|---:|---:|
| POM | 13.12 | 0.37 | 22.62 | 0.15 |
| MetaDistill-POM | 10.85 | 0.11 | 22.67 | 0.15 |
| LDE | 9.80 | 0.19 | 22.09 | 0.28 |
| EvoTF | 69.79 | 51.91 | 78.97 | 43.82 |
| GLEET | 20.86 | 0.48 | 24.35 | 0.47 |
| RLEPSO | 12.90 | 0.91 | 23.62 | 0.67 |

## 复现对照

在 baselines/ 下执行。每次修改归档、权重或生成逻辑时使用新的缓存目录，避免沿用已有同名 npz。保留原归档的机器可把 `--bundled` 换成 `--archive /home/yichenli/scaling/code/metabbo_experiments_20261126`。未把大体积中间轨迹上传到 Git。

```bash
python reference_audit.py --bundled --out runs/ref_grid
python -m baseline_gpu.validate --traces runs/ref_grid --out runs/grid
python reference_audit.py --bundled --functions 1 --budget 4437 --out runs/ref_cycle
python -m baseline_gpu.validate --functions 1 --budget 4437 --traces runs/ref_cycle --out runs/cycle
python reference_audit.py --bundled --functions 10 --seeds {1..20} --out runs/ref_twenty
python -m baseline_gpu.validate --functions 10 --seeds {1..20} --traces runs/ref_twenty --out runs/twenty
python summarize.py --grid runs/grid --cycle runs/cycle --twenty runs/twenty --cli runs/f10_check --out runs/report
```

bmi5 的工作目录为 `/home/yichenli/scaling/code/baseline_gpu_20261214/`，其中 `traces/`、`cycle/`、`timing/` 为原始缓存，`sync_audit/`、`sync_cycle/`、`sync20/` 为修正后的对照，`cli20/` 为正常入口记录。发布仓库工作副本为 `/home/yichenli/scaling/releases/ofm-bbob-git-20261213/`。后续从发布仓库运行，以免误用开发目录里的早期结果。
