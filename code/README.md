# 5 万题教师轨迹采集与五档因果 MoE 预训练

采集作业从冻结的 50,000 道题和每题搜索出的最优教师生成 5,000,000 条轨迹。预训练可单独运行一个规模，也可在 Slurm 上按 **0.5B → 0.1B → 0.2B → 0.01B → 0.05B** 串行运行五个规模。每个模型独立从头训练 1 个 epoch。已有完整轨迹时，直接从第 2 节开始。

五档模型可联合评测全部 60 个 checkpoint，也可用 `--model` 单独评测某档的 12 个 checkpoint。新评测在 GPU 上以 FP64 计算 BBOB、CEC2020、CEC2022、CEC2026 和 OOD300，并按可用显存批量推进独立 repeat。提交命令、逐 FE 改善记录、离线调整 AOCC 上下界和逐次结果导出见[闭环评测说明](evaluation/README.md)。原始与重算汇总都可用于[绘制 AOCC 曲线](evaluation/README.md#绘制-aocc-曲线)。

已跑完 v4 评测时，可在集群 CPU 上计算相对 AOCC，并直接在输出目录查看汇总表和 PNG/PDF 曲线。[一键运行说明](evaluation/README.md#在集群上计算相对-aocc-并出图)

0.5B 预训练 E1 与 RL E1 在 MetaBBO 的逐 repeat 终值对照使用独立入口。在仓库根目录运行 `bash scripts/setup_ofm_eval.sh` 即可在线安装环境并从 GitHub 下载评测题目。协议、Slurm 分阶段调度、回传 `all_summaries` 和历史 baseline 的对比见 [OFM 配对评测](ofm_benchmark/README.md)。

从登录节点将仓库克隆到计算节点可读的共享盘。请把下面的 `/shared/data/am50k` 和 `/shared/runs/` 换成集群上所有训练节点都能访问的实际路径。

```bash
git clone https://github.com/LiYichen99/scaling_law_AM.git
cd scaling_law_AM
```

### 从已有 checkpoint 启动正式 RL

在共享仓库目录执行 `bash rl/launch.sh` 可直接提交之前约定的 0.5B E1、4 台 × 4 张 A800、每卡 12 个 CPU、全局 batch 640 的实验。切换 checkpoint、卡数或 CPU 配额时，在同一条命令中指定实际值。例如，用两台机器各两张 GPU，从指定权重开始：

```bash
bash rl/launch.sh --checkpoint /shared/models/policy.pt --run-dir /shared/runs/policy_rl \
  --nodes 2 --gpus-per-node 2 --gpu-type auto --cpus-per-gpu 6 --global-batch 320
```

每张卡可给自己生成的候选计算 FP64 fitness。使用默认训练配方时，运行 `bash rl/launch.sh --fitness-backend gpu`，结果会写入独立的运行目录。权重和资源可以按上例指定。集群环境、CPU 复核、测速、续训及 TensorBoard 用法见 [RL 使用说明](rl/README.md)。

### 直接评测 0.5B 的 8 份 RL 权重

在 Slurm 登录节点、仓库根目录执行下列命令。`--rl-run-dir` 填存放 `weights_batch_0010.pt` 至 `weights_batch_0078.pt` 的训练目录。`--reference-eval` 填上次完整 scaling-law v4 评测的作业根目录，其中有 `plan.json`、`cases.jsonl` 和 `eval-python`。之前按模型分开评测时，可填旧的 0.5B 评测作业目录。三处路径均可换成集群实际共享路径。

```bash
git pull --ff-only origin main
python3 -m evaluation.submit_rl \
  --rl-run-dir /shared/runs/am512m_rl_5k_b640_e1 \
  --reference-eval /shared/evals/am_50k_e1_five_models_gpu_v4 \
  --run-dir /shared/evals/am512m_rl_batches_v4 \
  --gpus 8
```

这条命令直接提交正式 GPU 评测与后续 CPU 汇总。每张卡在开始处理对应批次时直接加载推理权重，复用上次评测的环境、函数实例、初始种群种子、策略种子和 AOCC 口径。第 **10、20、30、40、50、60、70、78** 批各跑 **34,220** 个案例，共 **273,760** 次。覆盖 BBOB、CEC2020、CEC2022、CEC2026 和 OOD300，每次 10,000 FE。

完成后看 `<run-dir>/summary/by_suite.csv` 和 `by_dimension.csv`。用 `checkpoint_id` 区分批次，例如 `0.5b-RL-B0078`。逐 FE 的最优值改善记录保存在 `shards/`，可直接用于重新计算 AOCC。作业超时后，给原命令加 `--retry` 可接着评测剩余案例。评测及续跑期间请保留原评测环境和函数资源，并在 `--rl-run-dir` 中保留同一批权重。

### 用 4 张 GPU 单独评测一个 RL checkpoint

在仓库根目录运行。示例选择第 30 批，4 张卡各自加载同一份权重，分别评测 8,555 个案例。换批次时，修改 `CHECKPOINT` 即可。请将参考评测及输出路径换成集群实际路径。

```bash
git pull --ff-only origin main
CHECKPOINT=/shared/runs/am512m_rl_5k_b640_e1/weights_batch_0030.pt
python3 -m evaluation.submit_rl \
  --checkpoint "$CHECKPOINT" \
  --reference-eval /shared/evals/am_50k_e1_five_models_gpu_v4 \
  --run-dir "/shared/evals/am512m_rl_v4/$(basename "$CHECKPOINT" .pt)" \
  --gpus 4 --shards 4
```

`--checkpoint` 接受 `weights_batch_NNNN.pt` 和 `resume_batch_NNNN.pt`，直接评测所选文件。结果写入本次输出目录的 `summary/by_suite.csv`。

## 1. 生成 5 万题的轨迹

```bash
bash collect/submit.sh --data-root /shared/data/am50k
```

默认申请单节点、2 张 GPU、24 个调度器 CPU。提交前按实际配额修改 [cluster.yaml](configs/cluster.yaml) 的 `collect.gpus` 和 `collect.cpus` 即可；`cpus` 是这个采集作业的 CPU 总数。`cpu_finish_workers: auto` 会根据分到的 CPU 数为后台处理分配进程。采集的资源数可以独立调整。

冻结输入包含原始问题 ID、问题定义以及每题对应的教师配方。50,000 道题共使用 19,668 个不同配方。问题生成与教师执行所需源码随仓库提供；冻结数据与采集依赖见 [GitHub Release](https://github.com/LiYichen99/scaling_law_AM/releases/tag/input-bundle-v1)。访问私有 Release 需要有该仓库读取权限的 GitHub 账号。若计算节点不能访问 GitHub，可以先在联网节点下载到共享盘：

```bash
python3 assets/fetch.py --dest /shared/cache/am50k/assets
bash collect/submit.sh --data-root /shared/data/am50k --cache /shared/cache/am50k --offline
```

采集环境使用 Linux x86_64、Python 3.10 和 CUDA 12 兼容驱动。若系统缺少 Python 3.10，可指定 `PYTHON_310` 或让脚本通过可用的 conda 创建。作业中断后，可以在原提交命令后加 `--resume` 使用同一个数据目录继续。采集需要指定队列时，在命令后附加 `--slurm-option=--partition=队列名`。

每道题采 D10、20、…、100，固定 instance 1，每个维度 10 个 repeat。每条轨迹有 100 个个体、99 次代转移和 10,000 次函数评估。训练使用 selection 后的种群、fitness、接受标记和量化前计算的已接受位移。每条轨迹直接写成一个独立的 NPZ。**5,000,000 个 NPZ 全部平铺在数据根目录的 `trajectories/` 下**，例如 `am50k/trajectories/P0000022_I001_D010_Ta330da2f28abb44a1ed1_R000.npz`。按此前同规模采集的分维度样本估算，轨迹约 8 TB（十进制）；本脚本默认还保留 2 TB 空闲，另需给训练环境和 checkpoint 留空间。

采集完成后，将整个数据根目录提供给训练节点，包括 `trajectories/` 和 `manifests/train.json`。清单中的相对路径允许把数据根目录换到另一块共享盘。已有完整旧版 TAR 时，在原数据根目录运行 `bash scripts/flatten_tar_to_npz.sh /shared/data/am50k`。脚本直接从每个 TAR 提取 10 个 NPZ，全部写入并记录完成后即删除该 TAR；整批转换结束后发布新训练清单。采集续跑和转换命令见 [采集说明](collect/README.md)。

## 2. 提交预训练

### 新实验提交五档串行训练

从仓库根目录在登录节点运行。选一个新的 `--run-root` 保存这组实验。

```bash
bash pretrain/submit_series.sh --data-root /shared/data/am50k --run-root /shared/runs/am_scaling_50k_e1
```

总命令一次提交五个 Slurm 作业并返回作业 ID。顺序为 **0.5B → 0.1B → 0.2B → 0.01B → 0.05B**。每次只运行其中一档，轮到下一档时由 Slurm 分配资源，登录终端可以关闭。请在五个作业结束前保留同一份共享仓库检出和数据清单。作业自动准备环境，五档共用同一份源轨迹索引、随机后缀采样计划和固定诊断样本。新格式下，首个作业从训练清单建立索引，训练按索引直接打开对应的 NPZ。

五个作业 ID 保存在 `<run-root>/series_jobs.json`。重复执行同一条总命令会显示已记录的 ID。换目录即可发起一套新的实验。

每个模型在 `<run-root>/<模型名>/` 下单独保存训练输出、日志和 TensorBoard，例如 `/shared/runs/am_scaling_50k_e1/0.1b/outputs/pretrain/`。上一档达到 E1、状态为 `complete` 且 12 组文件齐全后，下一档才可启动。提前停训、超时或训练失败会阻断后续作业。若某一档中断，可按下方续训示例单独恢复该档。用 `sacct -j <作业ID>` 核对队列状态，先前因依赖失败而取消的档位需按顺序重新提交。作业之间只传递完成状态，每档都重新初始化模型和优化器。

### 已提交原四档，只追加 0.05B

如果之前用 `pretrain/submit_series.sh` 提交了原四档，回到**原来提交作业的仓库目录**，沿用原命令的 `--data-root` 和 `--run-root`。后一目录中应已有 `series_jobs.json`。如果原命令指定了 `--cluster`、`--partition`、`--account`、`--gpu-type` 或 `--time`，追加时也带上相同选项。

```bash
git pull --ff-only origin main
bash pretrain/submit_series.sh --append-0.05b \
  --data-root /shared/data/am50k \
  --run-root /shared/runs/am_scaling_50k_e1
```

脚本读取原四档的作业 ID，将第五档接到原 0.01B 作业成功完成之后。0.05B 在 `<run-root>/0.05b/` 从头训练，复用 `<run-root>/shared/` 中的环境、数据索引、采样计划和诊断样本。成功追加后，第五个作业 ID 写回原记录。再次执行同一命令会返回已有作业 ID。 在命令末尾加 `--dry-run` 可以先查看第五档的资源和 Slurm 依赖。

旧版串行提交若中途遇到 Slurm 明确拒绝，原记录里只有部分作业 ID，可以先用原串行命令补齐四档提交，再执行追加命令。若 Slurm 已清理原 0.01B 的作业 ID，脚本会根据该作业的完成日志和 `sacct` 成功退出记录确认它已跑完。

如果原四档是用单档命令分别提交的，等原 0.01B 完成 E1 并保存最后一个 checkpoint 后，使用下面的 0.05B 单档命令。

### 单独提交某一档

需要独立运行时，选对应的一条执行。下列目录与上面的串行实验分开。

```bash
bash pretrain/submit.sh --model 0.5b  --data-root /shared/data/am50k --run-dir /shared/runs/am512m_1epoch
bash pretrain/submit.sh --model 0.1b  --data-root /shared/data/am50k --run-dir /shared/runs/am114m_1epoch
bash pretrain/submit.sh --model 0.2b  --data-root /shared/data/am50k --run-dir /shared/runs/am190m_1epoch
bash pretrain/submit.sh --model 0.01b --data-root /shared/data/am50k --run-dir /shared/runs/am10m_1epoch
bash pretrain/submit.sh --model 0.05b --data-root /shared/data/am50k --run-dir /shared/runs/am54m_1epoch
```

### 0.5B 单机 8 张 A800，有效 batch 为 512 packs

从仓库根目录执行以下命令，在新的输出目录从头训练 1 个 epoch。作业自动配置环境。若已有同一数据集、同一批量的五档实验共享目录，可在提交命令末尾加 `--shared-dir /shared/runs/am_scaling_50k_e1/shared` 复用索引和采样计划。

```bash
git pull --ff-only origin main
bash pretrain/submit.sh --model 0.5b --nodes 1 --gpus-per-node 8 --grad-accum-steps 2 \
  --data-root /shared/data/am50k --run-dir /shared/runs/am512m_8xa800_acc2_e1
```

每卡每次处理 **32 packs**，8 张卡合计 256 packs。累积两个微批次后，训练器对 **512 packs** 的梯度统一裁剪，再执行一次 AdamW 更新，`global_step` 增加 1。沿用 16 卡配方的学习率、按有效代转移计的预热、源轨迹顺序和 12 个保存点。TensorBoard 的运行参数会记录物理卡数、每卡 packs、累积次数和有效 batch。

两个微批次的有效监督坐标数通常不同。NLL 用整次更新的有效坐标总数归一化，MoE 负载均衡也用整次更新的专家选择统计。为此，每次更新会对其中一个微批次额外做一次前向计算，每卡一次只保留一个微批次的反向计算图。换卡数后浮点归约顺序和随机数流可能不同。

如需恢复这个 **8 卡**作业，重复同一条提交命令并追加 `--resume /shared/runs/am512m_8xa800_acc2_e1/outputs/pretrain/last.pt`。续训会核对原作业的卡数、每卡 packs 和累积次数。已有 16 卡作业的续训点仍按原 16 卡配置恢复。

双进程 CPU/Gloo 小模型对照中，累积梯度与同一批样本一次反向的最大绝对差为 `1.19e-7`。测试覆盖两个微批有效坐标数不同、一个 rank 的接受数为零，以及启用 dropout 的连续多步更新。8 张 A800 的实际显存和每步耗时以集群日志为准。

### 架构与共同训练配置

模型名是规模标签，表中的总参数量用于 scaling 曲线。各档每个注意力头都是 64 维，使用 16 个专家、Top-4，每个专家的中间宽度为主干宽度的两倍。

| 模型 / 配方 | 层数 | 主干宽度 | 注意力头数 | 专家中间宽度 | 实际总参数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0.5B](configs/pretrain_512m_50k.json) | 12 | 768 | 12 | 1,536 | 512,088,008 |
| [0.1B](configs/pretrain_114m_50k.json) | 6 | 512 | 8 | 1,024 | 114,388,680 |
| [0.2B](configs/pretrain_190m_50k.json) | 10 | 512 | 8 | 1,024 | 190,052,040 |
| [0.01B](configs/pretrain_10m_50k.json) | 2 | 256 | 4 | 512 | 9,794,504 |
| [0.05B](configs/pretrain_54m_50k.json) | 5 | 384 | 6 | 768 | 53,811,656 |

| 训练配置 | 默认值 |
| --- | --- |
| GPU / CPU | 2 个节点 × 8 张 A800 80GB；12 个 CPU/GPU，全作业 192 个 CPU |
| Batch | 每卡 32 packs，每次更新共 512 packs；每 pack 最多 99 代，后缀间隔离 |
| DDP | 每节点一个 torchrun，每张 GPU 一个 rank；每 rank 2 个 DataLoader workers |
| 模型结构 | 每层依次执行种群注意力、因果时间注意力、Top-4 MoE。无独立排名嵌入 |
| 精度与目标 | BF16 主干、FP32 时间注意力 SDPA；accepted-only 相对位移高斯 NLL 和 MoE 辅助损失 |
| 训练长度 | 1 个 source-pass epoch。打乱 500 万条源轨迹，每条抽一个随机后缀，打包后丢弃不足一个全局 batch 的尾批 |
| 优化器 / LR | AdamW，峰值 `2e-4`，最低 `1e-5`，按 2,475 万个有效代转移预热，随后按本轮计划余下的有效代转移做余弦衰减，至 E1 降到最低学习率 |
| 固定保存点 | E0.10、0.20、0.25、0.30、0.40、0.50、0.60、0.70、0.75、0.80、0.90、1.00，共 12 个。每个点同时保留完整续训 checkpoint 和推理权重 |
| 闭环诊断 | 在 E0.25、0.50、0.75、1.00 对同一组固定案例执行闭环，结果写入训练日志和 TensorBoard |
| 滚动续训点 | 每 250 次更新另存滚动 checkpoint，保留最近两份。最近一次完整保存可通过 `last.pt` 读取 |

集群需要在全部训练节点按相同路径挂载仓库、数据和作业目录，并提供可用的 CUDA 驱动、NCCL 网络和 Slurm。登录节点只用系统 Python 3 读取资源配置和调用 `sbatch`。需要指定分区或 GPU 的 Slurm 类型时，在训练命令后附加 `--partition <分区名>` 或 `--gpu-type <本集群的类型名>`。支持 `--account` 和 `--time`。给每个新实验单独的 `--run-dir`。

默认使用兼容的现有 CUDA 环境，或者在作业目录创建环境并安装 PyTorch 2.6.0/cu124。可在提交前导出 `TRAIN_PYTHON=/共享环境/bin/python` 指定现有环境，或用 `TORCH_INDEX_URL` 指定集群镜像。离线安装可通过共享 wheel 目录和 `PIP_NO_INDEX=1 PIP_FIND_LINKS=/共享/wheels` 配置。自动建环境需要可用的 Python 3.10（含 venv）或与所选 PyTorch wheel 兼容的更新版本。

### 查看 Slurm 实时进度

每个训练作业默认每 **30 秒**向 Slurm 标准输出写一行 `[progress]` 并立即刷新。五个模型的独立、串行和续训作业使用同一机制。可以用 `tail -f <run-dir>/slurm_logs/<作业名>-<作业ID>.out` 查看。下面是一行示例：

```text
[progress] 2026-11-24T08:15:30+00:00 job=12345 phase=training state=running global_step=125 source_epoch=0.0250 step_unchanged_s=0 status_age_s=2 metrics_step=125 loss=0.82 nll=0.81 lr=0.00012 grad_norm_max=0.74 phase_elapsed_s=620
```

- `global_step` 和 `source_epoch` 来自 rank 0 最近一次写出的训练状态。`metrics_step` 标明总损失（NLL 加 MoE 辅助损失）、NLL、学习率和梯度范数对应哪一次日志汇总。训练器每 25 步汇总一次，首次汇总前只有进度。
- 等待共享输入、环境准备、构建索引和采样计划时会显示当前阶段。闭环评测和保存权重期间，训练器分别报告 `state=evaluating` 和 `state=saving`。连续两行的步数可以相同。`step_unchanged_s` 表示观察到该步数已持续多久，`status_age_s` 表示最近一条训练状态距现在多久。判断训练是否推进时看这两个值及步数变化。
- 如果集群的静默超时较短，在**提交前**设置更短的输出间隔，例如 `export PRETRAIN_PROGRESS_SECONDS=10`，然后照常运行提交命令。单位为秒，取正整数。

原队列仍在等待调度时，在原共享仓库执行 `git pull --ff-only origin main`。这些旧作业开始执行共享环境脚本后就会启用进度输出。已启动的旧作业可从 `outputs/pretrain/status.json` 和 `events.jsonl` 查看实际进度。

## 用 TensorBoard 看训练

训练仍用上面的一条提交命令。一个独立的 CPU 进程将训练指标写到共享盘的 `<run-dir>/tensorboard/`。同学可以从自己的浏览器查看，不需要云账号或 API Key。串行作业例如用 `bash pretrain/view_tensorboard.sh --run-dir /shared/runs/am_scaling_50k_e1/0.1b` 查看 0.1B。

1. 在**能读取作业目录的集群登录节点**，从仓库根目录启动查看器。把示例路径换成提交训练时的 `--run-dir`，保持终端运行。

   ```bash
   bash pretrain/view_tensorboard.sh --run-dir /shared/runs/am512m_1epoch
   ```

2. 在**自己的电脑**另开终端，把下面的 `your-login` 换成刚才那台登录节点的 SSH 别名或 `用户名@主机名`。

   ```bash
   ssh -N -L 6006:127.0.0.1:6006 your-login
   ```

3. 在自己电脑的浏览器打开 [http://127.0.0.1:6006](http://127.0.0.1:6006)，进入 **Time Series** 或 **Scalars**。横轴是优化器更新步数。`train/nll`、`train/grad_norm_p95` 和 `train/lr` 每 25 步更新；`closed_loop/model_beats_teacher_fraction` 在每 0.25 epoch 闭环完成后更新，表示这批固定案例中模型最终误差低于教师的比例。

查看器只监听登录节点的回环地址。若本地 6006 已占用，可用 `ssh -N -L 16006:127.0.0.1:6006 your-login`，然后在浏览器打开 16006 端口。若集群提供 TensorBoard 面板，可直接把面板的日志目录设为 `<run-dir>/tensorboard/`。

已有作业（包括旧提交）也可从新版仓库运行上述查看命令，查看器会从 `outputs/pretrain/events.jsonl` 补出历史曲线，训练期间继续更新。关闭页面或查看器不影响 GPU 作业。离线集群可设置 `TENSORBOARD_PYTHON=/共享环境/bin/python` 指向装有 TensorBoard 的解释器，或在共享 wheel 目录准备 [TensorBoard 依赖](pretrain/requirements-tensorboard.txt) 后使用 `PIP_NO_INDEX=1 PIP_FIND_LINKS=/共享/wheels`。单独提交默认使用 `<run-dir>/envs/tensorboard/`，五档串行共用 `<run-root>/shared/envs/tensorboard/`。安装失败时，原始指标仍保存在 `events.jsonl`，可以稍后再打开查看器。

## 查看训练与续训

- Slurm 作业日志在 `slurm_logs/`。训练指标由 rank 0 直接写到共享盘的 `outputs/pretrain/`。`status.json` 给出当前状态、步数和 epoch，`events.jsonl` 记录 loss、梯度、路由、吞吐、显存以及每 0.25 epoch 的闭环结果。可在登录节点用下面的命令查看：

  ```bash
  cat /shared/runs/am512m_1epoch/outputs/pretrain/status.json
  tail -f /shared/runs/am512m_1epoch/outputs/pretrain/events.jsonl
  ```

- 在仓库根目录可用系统 Python 把本地记录导出为 CSV，包括训练指标、逐例闭环结果和曲线：

  ```bash
  PYTHONPATH=pretrain/src python3 -m source_pretrain.cloud export --out /shared/runs/am512m_1epoch/outputs/pretrain --destination /shared/runs/am512m_1epoch/csv
  ```

- 以上文件都在 `<run-dir>/outputs/pretrain/`。例如 `checkpoint_epoch_00.10.pt` 是 E0.10 的完整续训点，包含模型、优化器、进度和随机状态，`weights_epoch_00.10.pt` 用于推理和独立评测。12 个固定保存点分别命名，滚动清理后仍可单独读取。按 FP32 参数及 AdamW 状态估算，0.5B 的 12 组文件约 98 GB，0.05B 约 10.3 GB，五档共 60 组、约 169 GB（十进制）。滚动文件和写入中的临时文件还需额外空间。
- 进度按本轮参与训练的源轨迹数计算。某次优化器更新首次达到或跨过指定比例时保存，因此不能用更新步数直接乘以 0.1 定位 E0.10。
- 需要主动停训时，在 `outputs/pretrain/` 中创建 `STOP_REQUESTED`。确认 `status.json` 为 `stopped` 后，把该标记移走，再在原数据、原 GPU 拓扑及同一作业目录执行：

```bash
bash pretrain/submit.sh --model 0.5b --data-root /shared/data/am50k --run-dir /shared/runs/am512m_1epoch --resume /shared/runs/am512m_1epoch/outputs/pretrain/last.pt
```

续训时请选择创建 checkpoint 的模型、代码版本和作业目录。旧提交 `35bc68a` 的提交器使用当时的命令格式，需省略 `--model 0.5b` 并在命令前加 `MONITOR_MODE=off`。

资源分配见 [集群配置](configs/cluster.yaml)。

本地用原题 22、D10 的 10 条完整轨迹验证了平铺采集、旧 TAR 转换和训练读取。新采集的四个训练数组与旧样本逐元素相同，转换得到的 NPZ 与原包中的成员逐字节相同。平铺样本已走通缩小模型的前向和反向。双进程 CPU/Gloo 上的 DDP 梯度与拼接全局 batch 的最大绝对差为 `1.49e-8`。目标集群上双卡采集的吞吐、16 张 A800 每卡 32 packs 的实际显存和速度，需以该集群运行日志为准。
