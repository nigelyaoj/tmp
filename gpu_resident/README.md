# OFM 高维 BBOB：两个合批与 GPU 常驻

本目录是独立入口，原始 `ofm_benchmark/highdim.py` 和旧 FP32 `run.py` 均未修改。
原版归档、SHA256 记录位于上级 `results/original_backup/`。

## 配置与实现

- 权重：新版 BF16 512M `checkpoint_epoch_001.pt`，保持原模型结构、推理精度与边界修复。
- BBOB：F1–F24，instance=1，默认 20 repeats、种群 100、预算每次 `100*D`。
- OFM 每次输入 `[20, 1, 100, 100]`；每个 repeat 保有独立种群、context、seed、FE 和分组。
- 函数评分每次接收 `[20*100, D]` 的 FP64 CUDA 张量。内存开销大的函数在 GPU 内部分块。
- 种群、context、分组索引、噪声、候选点、fitness、稳定排序和 survivor 更新常驻 GPU。
- 初始化阶段沿用原 NumPy 随机流并一次上传，5000D 的预生成噪声约 4 GB。
- 循环外保存初始哈希与最终结果；循环中只有进度和原模型内部少量 routing 计数的 CPU 同步。
  这不是完全无 CPU 同步的模型实现。BF16 autocast 权重缓存跨 group 复用。
- 评分保持 FP64；没有将 BBOB 降到 BF16/FP32。最优值与矩阵初始化来自已认证的原版实例。

`search.py` 实现搜索，`objective.py` 复用原实例并执行数值认证，
`bbob_formulas.py` 实现 24 个 GPU 函数，`run.py` 负责单问题运行与结果落盘。

## 在 bmi5 运行

工作目录：
`/home/yichenli/scaling/code/metabbo_experiments_20261126/experiments/ofm_highdim_acceleration_20261210`

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=.:code:code/pretrain/src OFM_HIGH_BBOB=cuda \
/home/yichenli/scaling/envs/metabbo-base-20261126-py11/bin/python -m gpu_resident.run \
  --checkpoint /home/yichenli/scaling/model_artifacts/v10_diverse20k_moe512m_hybrid_opt_lr2e4_20261105/checkpoint_epoch_001.pt \
  --assets /home/yichenli/scaling/code/metabbo_experiments_20261126 \
  --dimension 1000 --function 10 --repeats 20 \
  --out gpu_resident/runs/d1000_f10
```

5000D 可改为 `CUDA_VISIBLE_DEVICES=1`、`--dimension 5000`，并使用独立输出目录。
F1–F24 通过 `--function` 选择。配置或源文件有变化时使用新输出目录；同配置完成结果可直接读取。

输出：`config.json`、`history.json`、`per_run.json/csv`、`winners.npy`、`summary.json`。
预算计数只包含正式搜索；初始化认证和最终原评分器复核单独记录，不占 FE。
计时比较采用 setup + search，模型加载和最终复核单列。

## 验证记录

- `qualification_aligned/summary.json`：500D、1000D × 24 函数，各 2000 个点，包含边界、最优点及其邻域。
  容差为 `1e-10 + 1e-10*abs(f_ref-f_opt)`；不是声称 CPU/GPU 所有浮点值逐位相同。
- `ordering_validation_aligned/summary.json`：重复候选点的稳定排序，以及 200/2000 点评分批大小的数值与排序比较。
- `state_validation/summary.json`：与未改动的原搜索器比较 56 条短轨迹，逐点哈希、fitness、FE 和返回字段一致；
  该隔离测试使用同一个原评分器和确定性 proposal，专门核验搜索状态更新。
- 同文件还单独验证真实 BF16 模型 batch=20 的 CPU/GPU proposal 后处理，200000 个坐标逐位一致。
- `bench_d1000/`：完整 20 repeats。与原搜索器 batch=20 对照，最终点用原评分器重算的 20 个值全部逐位一致。
- `bench_d5000/`：完整 20 repeats，并对最终最优点执行原评分器复核。

最初的重复点检查在 F8/9/17/18/19 发现 D-1 项归约受行对齐影响。
最终实现补零到 D 项后求和，修复同一点产生末位差异导致的并列排序变化。
失败的初始记录保留在 `ordering_validation/`，最终结果见带 `_aligned` 的目录。
该修复不涉及计时使用的 F10 路径。计时启动时的源码快照与哈希保存在上级
`results/gpu_benchmark_source/` 及各次运行的 `config.json` 中。

## batch=2 与 batch=20 的数值差异

`expert_diagnosis.json` 记录了真实输入的分层比较。首层注意力和归一化一致；MoE router logits 有微小差异，
但所选专家相同。专家输入一致，其线性层输出开始出现 BF16 末位差异。
每个专家的 token 总数随 batch 改变，矩阵计算形状随之改变。关闭 BF16 reduced-precision reduction 未消除差异。
原版 `parent_midpoint` 在边界不连续，少量跨边界分支变化会放大坐标差异，随后搜索选择与迭代进一步放大。
因此固定 seed 不等于跨 batch 逐位复现。保持原 batch=2 才能以该运行配置作为逐位对照。

官方背景说明：https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html

## 计时结果的范围

两张 RTX A6000 分别跑 1000D、5000D，每个维度只有一张卡。
本轮计时函数是 F10；三个问题的时间为 F10 成本乘 3，不代表测了三个不同函数，也不能直接推广到全部 24 个函数。
原版 1000D 是完整 20 次实测；原版 5000D 按此前约定使用 2 次实测乘 10 外推。
新 GPU 版本两个维度均实测完整 20 次。最终汇总见上级 `results/gpu_acceleration_summary.json`。
