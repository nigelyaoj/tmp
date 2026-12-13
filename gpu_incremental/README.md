# BBOB 旋转增量复用

这是 `gpu_resident/` 双合批版本之上的独立实现。原始 OFM、双合批版本及其计时记录均保留。
OFM 权重、BF16 推理、batch=20、随机数、FE、instance、parent_midpoint、MoE counts 分发代码均不变。

## 计算方式

一次 CCGA group visit 只修改 G=100 个维度，父代和子代共享其余维度的 context。
对函数第一段线性变换，设仿射输入为 `u(x)=scale*x+shift`，旋转矩阵为 `R`：

```
z_context = u(context) @ R
z_candidate = z_context + (u(candidate)[G] - u(context)[G]) @ R[G, :]
```

`objective.prepare_group` 在每个 visit 开始时重新计算完整 `z_context`，并缓存该 group 的矩阵行。
父代和子代共享缓存。每个 repeat 的 context、group、矩阵行和增量独立，以 GPU batched matmul 计算。
不会跨 visit 持续累加旋转误差。所有这些运算保持 FP64。

17 个含旋转的 BBOB 函数复用第一段线性变换。没有旋转的函数直接沿用完整 GPU 评分；
对于旋转之间存在非线性变换的函数，后续旋转仍完整计算。因此 F10 的收益不能直接套用到全部 24 个函数。
`BBOBScore` 显式声明第一段矩阵及仿射输入，之后的函数公式沿用双合批版本。

准备好 group 后，`GPUObjective.__call__` 的输入必须是 20×100 个候选点，且 group 外坐标与 context 相同。
搜索器构造这些点；需要任意全维点评分时先调用 `clear_group()`。
初始化种群用完整旋转，最终最优点还会用原评分器独立复核。

## 运行

在 bmi5 的实验工作目录运行，输出目录与双合批版分开：

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=.:code:code/pretrain/src OFM_HIGH_BBOB=cuda \
/home/yichenli/scaling/envs/metabbo-base-20261126-py11/bin/python -m gpu_incremental.run \
  --checkpoint /home/yichenli/scaling/model_artifacts/v10_diverse20k_moe512m_hybrid_opt_lr2e4_20261105/checkpoint_epoch_001.pt \
  --assets /home/yichenli/scaling/code/metabbo_experiments_20261126 \
  --dimension 1000 --function 10 --repeats 20 \
  --out gpu_incremental/runs/d1000_f10
```

5000D 修改维度和输出目录，可使用另一张 GPU。
默认预算每次 `100*D`；计时含 setup 与完整 search，不含模型加载及最终原评分器复核。

## 精度与结果

- `validation/summary.json`：500D、1000D × 24 函数 × 普通点/边界/最优点邻域，共 144 项，每项 2000 点。
- `validation_d5000/summary.json`：5000D F10 的同三项检查。
- 与原评分器及完整 GPU 版分别比较，容差 `1e-10 + 1e-10*abs(f_ref-f_opt)`。
- 普通点、边界的稳定排序一致；相同候选点的并列评分全部逐位相等。
- 最优点邻域有部分 CPU/GPU 排序差别，数值都在容差内；这些批次与完整 GPU 版的评分逐位一致，
  差别已存在于完整 GPU 评分中，不是旋转增量引入的。
- `bench_d1000/`、`bench_d5000/` 记录完整 20 次计时。只有 `summary.json` 生成才表示该次运行完成。
- `collect_incremental_timings.py` 对比两版最终点的所有坐标和原评分器复核值，
  汇总至上级 `results/incremental_acceleration_summary.json` 及对应 CSV。

计时仍使用 F10；三问题时间只按同等成本乘 3。原版 5000D 的 20 次耗时沿用此前 2 次实测乘 10 的估算。
