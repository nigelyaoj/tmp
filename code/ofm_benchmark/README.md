# OFM 0.5B 预训练 E1 与 RL E1 的 MetaBBO 终点评测

同一份清单上评测 `weights_epoch_01.00.pt` 与 `weights_batch_0078.pt`。启动时提供实际文件路径，两组均用 checkpoint 自带配置、BF16 主干、FP32 时间注意力、固定 N100、温度 1。正式运行的两个模型采用相同的初始化、分组、采样种子和批量形状。本表统计每个 repeat 的终值。旧 scaling-law AOCC 评测入口仍在 `evaluation/`。

## 一次准备

在可以联网的 Linux x86_64 集群登录节点上，更新仓库并进入仓库根目录。运行一条命令：

```bash
bash scripts/setup_ofm_eval.sh
```

脚本自动选择或安装 Python 3.11，通过 PyPI 和 PyTorch 官方源安装依赖，随后从本仓库的私有 GitHub Release 下载约 391 MB 的正式题目资源，校验后解包并编译高维 CPU 参考实现。默认写到共享 checkout 内的 `.ofm-eval/`，可重复执行。已登录且可读本仓库的 GitHub CLI、HTTPS Git 凭据，或具备仓库 Contents 只读权限的 `GH_TOKEN` 均可用于下载。只配置了 SSH 密钥的集群可在运行前用 `gh auth login` 登录 GitHub CLI。无需传送环境包，也无需手工传题目包。

推理和数值目标使用 `.ofm-eval/venv/`；连续控制子进程自动使用 `.ofm-eval/control/`，以便 PyTorch 和 JAX 分别加载匹配的 CUDA 库。准备环境无需占用 GPU。网络访问、编译工具和自定义共享安装目录的设置见[资源说明](ASSETS.md)。

## 正式评测

```bash
bash scripts/eval_ofm_pretrain_vs_rl.sh \
  --pretrain-ckpt /shared/runs/0.5b/outputs/pretrain/weights_epoch_01.00.pt \
  --rl-ckpt /shared/runs/am512m_rl_5k_b640_e1/weights_batch_0078.pt \
  --out /shared/evals/ofm_e1 \
  --gpus 8 --cpus-per-gpu 12
```

`--gpus` 是整个作业的卡数，可跨节点；一个 Slurm task 绑定一张 GPU。按集群配置可加 `--partition NAME`、`--gpu-type a800`，在已有分配内可加 `--allocated`。使用支持跨节点 flock 和原子 rename 的共享输出盘。作业中断后原命令重提，将接着跑尚未完成的 repeat 批次。作业号和日志由 Slurm 返回，日志保存在 `<out>/logs/`。

每卡加载两份模型，依次评测同一批 repeats。默认常规每批 4 条，控制和高维每批 2 条；可在新评测开始前用 `--lanes`、`--control-lanes`、`--highdim-lanes` 设置，各自范围 1–20。请保持两个 checkpoint 的批量设置一致。低维 BBOB、CEC2020、CEC2022 和 CEC2026 默认用 GPU FP64 打分。HPO-B、Protein Docking、UAV、CEC2013 和 dm_control 由 CPU 计算目标或回报，Brax 使用 GPU。高维 BBOB 默认尝试与归档 FP64 参考点对齐的加速路径，遇到不兼容的 CUDA 后端回退参考实现。可用 `OFM_HIGH_BBOB=cpu` 强制 CPU 路线，`OFM_NATIVE_CACHE` 指向可写的编译和旋转矩阵缓存，`OFM_CONTROL_CACHE` 指向 JAX 缓存。

**低维 BBOB 和 CEC 的精度与预算。** 每个 repeat 按归档种子生成 100 个原始坐标，以 CPU 参考实现计算首批 fitness 并保存两项哈希。接下来的 99 代在 GPU 上执行坐标变换、FP64 打分和父子选择，共 9,900 次打分。搜索结束后用 CPU 参考实现额外复算一次赢家坐标。搜索预算为 10,000 FE，复核另计 1 次。`per_run.csv` 的 `best_raw` 是搜索过程中记录的最好值，`cpu_winner_raw` 是同一坐标的 CPU 分数。两者允许的误差为 `1e-10 + 1e-10 × |CPU 分数 − 函数最优值|`。接近并列时，CPU 与 GPU 的舍入差异可能改变后续轨迹。

正式命令默认 `--synthetic-backend cuda`。需要复现 CPU 打分时可用 `--synthetic-backend cpu`。同一次对照中的两份权重共用同一后端和并发设置。已有作业用原代码和输出目录续跑，新版 GPU 评测请指定一个新的 `--out`。已安装过旧版环境的集群，更新代码后再执行一次 `bash scripts/setup_ofm_eval.sh`，脚本会补齐 Triton 所需的 setuptools 并复用现有题目文件。

| 顺序 | 套件 | 每模型配置数 | 每个 repeat 的 FE |
|---|---|---:|---:|
| 1a | BBOB F1–24/I1/D10,30,50,70,100；CEC2020 的 38 个组合、CEC2022 的 24 个组合、归档 CEC2026 的 29 个 D30 函数（CEC2017 F1,F3–30） | 211 | 10,000 |
| 1b | HPO-B 的 177 项、Protein Docking 的 80 项、UAV 的 14 项 | 271 | 2,000 |
| 2 | 全部 9 个 dm_control，以及 Brax 的 inverted_pendulum、inverted_double_pendulum、hopper、walker2d、ant | 14 | 2,000 |
| 3 | BBOB F1–24/I1/D500,1000,3000,5000；CEC2013 LSGO F1–15（F13/14 为 D905，余下 D1000） | 111 | 100 × D |
| 4 | Brax reacher、swimmer、halfcheetah、pusher | 4 | 2,000 |

每个配置 20 次。每一阶段两模型完成后导出，再进入下一阶段。控制任务在各自阶段先完成首批正式 repeats，用这些真正计入结果的批次实测搜索和独立测试时间，以此优先调度较快的任务。每个控制候选用 3 个固定搜索种子，三条模拟轨迹合计 1 FE。赢家另用 100 个独立种子评估。归档 FE 预算与种子已经固定在 `cases.json.gz`。

## 高维如何调用模型

1. 用该 repeat 的归档种子在原生边界生成 100 个完整 D 维点，真实打分，把最好点作为全维上下文。
2. 打乱坐标并均衡划分为 `ceil(D/100)` 个不重叠的组，每轮访问完各组后重新分组。D500 是 5 个 100 维组，D905 是 5 个 91 维组和 5 个 90 维组。
3. 访问一组时，将每个父代在这组的坐标填进同一上下文；其余坐标固定。重新评价这些**完整 D 维点**，得到当前上下文下父代的真实 fitness。
4. 向 OFM 输入这组的 100 个父代、100 个全维 fitness 和真实组宽。小于 100 的组只在输入张量中补维。模型从 H=1 预测一代，组间不复用 KV 缓存。每次调用都有独立的归档噪声种子，使用 `parent_midpoint` 修复越界坐标。
5. 将孩子放进父代使用的同一个全维上下文，真实打分。对这 100 个父代和 100 个孩子按 fitness 稳定排序，保留最好的 100 个组内向量。并列时保留原有顺序。新的完整点确实改进历史最优时才更新上下文。拼接后的种群存储只供下一组取坐标，不能把它当成一批已经联合评价的解。
6. 初始化、父代重评、孩子打分都计入预算。D500 的 50,000 FE 可以跑 249 次完整组提案和最后一次仅父代重评；返回的是所有真实全维评价中的最好值。固定种子和合批形状可用于同一案例的两份 checkpoint 对照。

## 返回和合表

完成后只需回传 `<out>/all_summaries/`，需要单文件时可执行：

```bash
tar -C /shared/evals/ofm_e1 -czf /shared/evals/all_summaries_ofm_e1.tar.gz all_summaries
```

- `pretrain_e1/per_run.csv`、`rl_e1/per_run.csv` 是比较 baseline 的原始终值表。每份完整时有 12,220 行，含套件、原函数或任务、维度、实例、repeat、种子、FE、`best_raw`；有已知 optimum 时另有 `final_regret`。高维包含初始化/父代/子代的 FE、模型调用数和实际后端。Control18 同时保留搜索回报、独立测试回报的均值与样本标准差以及两类 episode 数。只需比较终值时无需传模拟轨迹或工作目录。
- 每份 `per_function.csv` 含 611 个配置的均值、中位数、跨 repeat 样本标准差；`paired_by_function.csv` 并列两模型均值和 RL 减预训练的差值。普通任务的 `best_raw` 越低越好；控制的独立 `mean_test_return` 越高越好。`by_suite.csv`、`by_dimension.csv` 提供覆盖度和指标方向。各函数的原始目标尺度不同。 `complete.json` 记录实际数量、完成阶段和运行配置指纹。终值表本身无法重算 AOCC。

### 与历史 baseline 合表

持有历史 baseline 归档的人收到 `all_summaries/` 后，可在本地运行以下命令。将示例路径替换为实际目录。

```bash
python3 -m ofm_benchmark.compare \
  --archive /path/to/baseline_archive \
  --summaries /path/to/returned/all_summaries --out /path/to/paired_results
```

`paired_endpoints.csv.gz` 逐行给出同套件、函数／任务、维度、实例、repeat、seed、实际 FE 的 OFM 与历史 baseline 终值。 `coverage_by_method.csv` 记录每个归档方法的匹配数及预算／种子不同的记录；历史上缺跑或不支持的格子留缺。低维旧 OFM 采用 233 的版本，避免与 A800 镜像双计。Control18 以独立回报比较。只有案例对齐的记录才进入配对表。

当历史端点也记录初始哈希时，配对表额外给出初始坐标与 fitness 是否逐位一致；缺少历史哈希时留空。不同 baseline 可以有自己的初始化策略，相同种子和预算只代表同一评测格子。归档的 233 和 A800 上个别相同输入的 fitness 也有数值差异。高维逐点评价回放和完整预算测试见[核验记录](highdim_backends/README.md)。
