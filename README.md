# OFM 高维 BBOB：模型、代码与评测记录

**六个 baseline 的加速代码、模型与 500D / 1000D 复核见 [交接文档 2](baselines/HANDOFF_2.md)。**

**接手评测请先读 [HANDOFF.md](HANDOFF.md)。** 当前交付含 10000D 的 23 个函数、460 次完整运行，F15 未纳入。交接文档列出了各函数耗时、验证范围、原机任务位置和换机复现步骤。

本仓库整理新版 **OFM 512M E1 `checkpoint_epoch_001.pt`**、保留的原版评测代码、GPU 合批与旋转复用实现、运行环境，以及 5000D / 10000D 结果。评测只覆盖 BBOB F1–F24，instance 保持为 1。

## 结果入口

- [5000D 加速前后对比](results/d5000_comparison/README.md)：F10 的原版 2 次实测外推至 20 次，137.54 分钟；GPU 合批 20 次实测 19.61 分钟；加入首层旋转复用后 4.46 分钟，约 **30.83×**。这不是 24 函数整体加速比。
- [10000D 逐函数结果与完成状态](results/d10000/README.md)：24 函数 × 20 repeat × 每次 1,000,000 FE；详见 [完成状态 JSON](results/d10000/summary.json)、[逐函数 CSV](results/d10000/per_function.csv)、[逐 repeat CSV](results/d10000/per_run.csv)。缺失结果会明确列出，不计入完成数量。
- [原始实验记录](results/raw/) 包含配置、种子、时间、history、winners、验证记录和执行时源代码快照。保留历史失败任务的记录，省略与评测无关的其他进程信息及设备标识清单。

10000D 结果来自原始 8 卡任务与 F1/F15 补跑的合并。原始任务耗时 3 小时 46 分 48 秒，只完成 22 个函数；**没有完整 24 函数一次连续 8 卡运行的实测总时长**。不同函数耗时差异很大，不能用 F10 耗时乘 24 代替全套测量。

## 文件组织

| 路径 | 内容 |
|---|---|
| `models/` | 原始 checkpoint、SHA256、配置、权重实际 dtype 信息 |
| `code/` | 实验实际使用的 OFM policy 与评测公共代码；`highdim_reference.py` 保留原逻辑 |
| `gpu_resident/` | 20 repeat 模型推理合批、函数 evaluation 合批、搜索数组驻留 GPU |
| `gpu_incremental/` | 在 GPU 驻留版基础上复用首层旋转上下文；5000D F10 计时版本 |
| `gpu_incremental_ordered/` | 有序 FP64 cosine 累加修复，供完整函数评测使用 |
| `gpu_large/` | 扩展至 10000D 的实例构建、完整稠密 MGS 旋转、GPU 搜索 |
| `assets/` | BBOB 原生参考实现、CUDA 源代码、原机器编译的共享库及许可证 |
| `original/old_fp32/` | 用户提供的旧版固定 FP32 入口及相邻源码，仅作参考，不包含旧权重 |
| `results/raw/original_backup/` | 未改动原版的完整归档、原始 `run.py` 及 SHA256 清单 |
| `environment/` | Python / CUDA / GPU 信息、完整包清单、BBOB 精确依赖与环境脚本 |
| `scripts/` | 整理、结果汇总、文件验证脚本 |

原始记录中的绝对路径是实验溯源信息，不要求另一台机器存在相同目录。下面的复现命令使用仓库相对路径。

## 克隆与模型校验

```bash
git lfs install
git clone https://github.com/nigelyaoj/tmp.git
cd tmp
git lfs pull
python3 scripts/verify_bundle.py --model
```

模型文件大小为 2,048,752,292 字节，SHA256：

```text
4040cad30cf3e645d17a1aa3ecd0c2757d453fb8f21677aefe833d0d0582e057
```

“BF16”表示推理使用 BF16 autocast；磁盘 checkpoint 的 tensor dtype 以 `models/manifest.json` 为准，不能从名称推断文件已转换为 BF16。checkpoint 保持原字节，加载使用本项目原有 `torch.load(..., weights_only=False)`。

## 环境与启动

实测环境为 Linux x86_64、Python 3.11.5、PyTorch 2.6.0+cu124、Triton 3.2.0、8×RTX A6000 48GB。完整版本信息见 `environment/runtime.json`。

```bash
# 需要已安装 Python 3.11、venv、g++ 和可用 NVIDIA 驱动。
bash environment/bootstrap.sh
source .venv/bin/activate
source environment/activate.sh
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
```

依赖文件锁定 BBOB 所需的实际安装依赖闭包；`installed_packages.json` 另保留原始环境完整包清单。原环境存在 donor 库覆盖，例如实际 cuDNN 版本不同于 PyTorch 包声明；差异完整记录在 `environment/dependency_deviations.json`。`bootstrap.sh` 用 `--no-deps` 安装全部精确版本并逐项核对，避免解析器擅自替换实际测试版本；因此 `pip check` 仍可能报告这些已记录差异。本仓库提供环境重建材料，不是完整虚拟环境或操作系统镜像。首次使用 Triton 会编译内核，首次构造旋转也有准备开销。

5000D 历史路径需要原生 BBOB 库：仓库保留原机器 Linux x86_64 共享库。若目标机器安装 `nvcc`，入口会从源码按当前 GPU 架构重新编译并缓存。迁移到 A800/H20 等不同 GPU 应安装与 PyTorch CUDA 兼容的工具链后重新构建，并重跑验证；不能把 A6000 实测时间直接当成其他 GPU 的结果。

## 重现 5000D 对比

```bash
source environment/activate.sh

# 原版：与报告相同，先测 2 次，再外推到 20 次；默认每次 100*D FE。
CUDA_VISIBLE_DEVICES=0 python time_one_problem.py \
  --checkpoint models/checkpoint_epoch_001.pt --assets assets \
  --out runs/d5000_original_r2 --function 10 --dimension 5000 \
  --repeats 2 --lanes 2 --modes reference

# 合批 + GPU 驻留：完整 20 次。
CUDA_VISIBLE_DEVICES=0 python -m gpu_resident.run \
  --checkpoint models/checkpoint_epoch_001.pt --assets assets \
  --out runs/d5000_resident --function 10 --dimension 5000 --repeats 20

# 加首层旋转复用：与报告相同的 F10 版本。
CUDA_VISIBLE_DEVICES=0 python -m gpu_incremental.run \
  --checkpoint models/checkpoint_epoch_001.pt --assets assets \
  --out runs/d5000_incremental --function 10 --dimension 5000 --repeats 20
```

若要完整原版 20 次，将首条的 `--repeats 2` 改为 `--repeats 20`，保留 `--lanes 2`。每次复现实验使用新的输出目录。上述历史版本的 F10 已验证；完整 F1–F24 应使用 `gpu_incremental_ordered` 或 `gpu_large`，不要忽略历史 F3/F4/F15/F24 精度失败记录。

## 10000D 全套复现

先在目标机器验证 500D / 1000D 全部 24 函数：

```bash
source environment/activate.sh
CUDA_VISIBLE_DEVICES=0 python -m gpu_large.validate \
  --assets assets --out runs/qualification --dimensions 500 1000

# 调度器为每张卡加载一个常驻模型；每个函数的 20 repeat 同卡合批。
python run_bbob_large_suite.py \
  --checkpoint "$PWD/models/checkpoint_epoch_001.pt" \
  --out runs/d10000_full --validation runs/qualification/summary.json \
  --gpus 0 1 2 3 4 5 6 7 --dimension 10000 --budget 1000000

python inspect_large_suite.py runs/d10000_full
```

单函数短预算检查：

```bash
CUDA_VISIBLE_DEVICES=0 python -m gpu_large.run \
  --checkpoint models/checkpoint_epoch_001.pt --out runs/smoke_d10000 \
  --dimension 10000 --functions 1 --repeats 20 --budget 2400
```

20 repeat 的初始化种群、随机计划、搜索状态与函数数据驻留 GPU；实例初始化仍有 C++/CPU 随机数生成与分块上传，日志和结果也会回到 CPU。MoE 专家 counts 的 CPU 同步按用户要求未改动，不能称为完全没有 CPU 工作。

## 验证范围与数值约定

- `results/raw/large_mgs_all24_validation/summary.json`：500D 与 1000D × F1–F24 共 48 项，每项 128 个点，与原生参考比较，全部通过。
- `results/raw/incremental_acceleration_summary.json`：首层旋转复用共 147 项校验，每项 2000 个点。普通/边界排序与重复点 tie 一致；极近最优点的 10 项排序差异在完整 GPU 路径已存在，不保证低于分数容差的排序。
- 原生评分容差为 `1e-10 + 1e-10 * abs(reference - optimum)`。同一 batch=20 的 GPU 驻留版与增量版，5000D F10 最终坐标和原生重评分逐位相同。
- 改变 BF16 MoE 的 batch shape 会改变浮点舍入，随后可能改变优化轨迹。**不声称原版 batch=2 与 batch=20 最终结果逐位一致。**
- 10000D 每个函数搜索前检查完整旋转与增量旋转的 2000 点结果，并对最终 20 个解完整重评分。10000D 全部函数未与原先仅支持至 5000D 的入口逐点对比。
- F15 的 D10000 旋转曾因正交性诊断阈值失败。完整 1 亿元素与独立 CPU MGS 参考逐位相同后，仅该维度/种子阈值改为 `1.5e-9`。证据见 `results/raw/rotation_d10000_f15_reference/summary.json`。
- `gpu_large` 当前校验/CLI 范围到 10000D；本仓库不提供已经实测的 50000D 结果。

## 溯源与完整性

`python scripts/summarize_release.py` 从原始记录重建汇总，核对种子、FE、重复次数和最终误差。`python scripts/verify_bundle.py --model --require-complete` 额外要求 10000D 已有全部 480 条完整结果。运行中新目录与缓存不进入 Git。

归档与第三方代码保留随附许可证，特别是 IOH 的许可证。这里的整理没有新增模型或项目的授权许可。
