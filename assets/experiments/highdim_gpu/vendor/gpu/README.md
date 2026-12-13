# SOEA GPU 评价

目标目录为 `/home/yichenli/downtown/SOEA`，现有基线继续通过 `run.sh` 启动。

| 测试集 | 本次支持 |
|---|---|
| 无约束 BBOB | F01–F24，500、1000、5000 维，实例 1 |
| CEC2013-LSGO | F01–F15。F13/F14 是 905 维，其余是 1000 维，使用随包的固定原始数据 |

## 使用

```bash
cd /home/yichenli/downtown/SOEA

# 查询提交清单
bash run.sh --suite bbob --dimension 500 1000 5000 \
  --evaluation auto --gpu 0 1 2 3 4 5 6 --workers 7 --dry-run
bash run.sh --suite cec2013-lsgo \
  --evaluation auto --gpu 0 1 2 3 4 5 6 --workers 7 --dry-run

# 小规模验证
bash run.sh --suite bbob --dimension 5000 --function 10 \
  --algorithm ga --budget 1200 --evaluation cuda --gpu 0 --output validation/own
```

- `--evaluation auto` 根据本机试测的批量阈值分配 CPU/GPU，适合实际运行。`--evaluation cuda` 将支持 CUDA 的评价强制送到 GPU，适合验证和固定后端实验。`--evaluation cpu` 使用 CPU。BBOB F01–F05、F08、F20 沿用 CPU 评价。
- `--gpu` 接收可见 GPU 的编号。配合 `--workers` 使用设备队列，7 个 worker 和 7 个设备时每卡最多一个本任务 worker。
- 每个结果同时保存 `cpu_evaluations` 和 `gpu_evaluations`。矩阵与题库常量的构建没有 FE，评价点不会因分块重复计数。预算核验覆盖完整算法入口。

## 计算与复跑

BBOB 保留固定平移、旋转、函数公式和 CPU 非线性操作。GPU 用 FP64 按参考顺序完成旋转构造、初始化稠密乘积和批量旋转。相同矩阵在一次运行内驻留显存，确定性的旋转默认在节点本地 SSD 跨运行复用。首次缺失时会先读 `cache/rotations/` 中已验证的共享缓存。可设置 `SOEA_ROTATION_CACHE` 指定其他位置。

CEC2013 使用 FP64 CUDA 组件评价，验证容差为 `rtol=1e-9, atol=1e-6`。两种后端的浮点尾数可能不同。要在 CEC2013 同一实验内使用固定数值后端，可显式选择 `cuda` 或 `cpu`。

当前构建使用 A6000 的 SM 8.6 和现有 CUDA 11.8。`bash gpu/build.sh` 可从本目录源码重建。逐题对照、批量耗时和 FE 验证在 `validation/cuda/` 与 `validation/cuda_runner/`，自动分流的阈值在 `gpu/policy.json`。
