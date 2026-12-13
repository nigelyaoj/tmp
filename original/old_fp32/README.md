# Random + frozen 512M AM + CCGA

在目标 Linux GPU 服务器解压，在本项目目录运行。使用已有 CUDA PyTorch（原实验 2.6 + CUDA 12.4）、NumPy、Python 3.10+ 和 g++。仅在本机读取权重。解压包中不含 checkpoint、SSH 配置或实验数据。

```bash
python selftest.py
python benchmark/build.py
export AM_ROOT=/实际的AM实验目录
CUDA_VISIBLE_DEVICES=0 python run.py --suite bbob --dims 500 --functions 1 --repeats 1 --out results
CUDA_VISIBLE_DEVICES=0 python run.py --out results
```

AM_ROOT 内递归查找唯一的 batch_0010/model.pt。也可用 AM_CHECKPOINT 或 --checkpoint 指定服务器已有文件。默认模型的 SHA-256 是 ce59e245df9327b0ab3dae45622ae78ff1ce635bab3d3f85d4a6b0e57c7e7463。其他同架构权重需要显式传 --config 指向与其匹配的 ModelConfig JSON；不同模型架构需要适配。权重按原有 model 字段严格加载，冻结后推理。

默认两套共 1,740 例，各重复 20 次（BBOB 1,440 例，CEC2013 LSGO 300 例），每例 100D FE。BBOB instance 1、F1–F24、500/1000/5000 维。CEC2013 LSGO F1–F15 按原生维度，F13/F14 为 905 维，其他为 1000 维。每周期均衡随机分组，最多 100 维；905 维分为五组 90 和五组 91，AM 输入补零并传入真实维度。100 个父代在共享上下文中重新评估，AM 提出 100 个子代，一组一代。案例输出 result.json 含最优值、误差、FE、种子和后端标识。重新运行原命令会跳过同配置完结案例，未完结案例从最近已保存周期恢复。更换权重、代码或硬件请另用输出目录。

单跑 CEC 可用 python run.py --suite cec2013，函数子集由 --cec-functions 指定。结果按套件分目录；F14 只报告实际最好值。CEC 使用随包 NumPy 参考实现及固定数据。AM 用单卡 FP32；随包 BBOB 为 CPU C++ 参考实现，5000 维旋转函数可能较慢。可用不同 GPU 分别用 --suite bbob --functions 或 --suite cec2013 --cec-functions 划分互不重叠的函数。终点误差比较前，请与原服务器做相同种子的数值核对；此包未在目标卡或目标权重上验证逐位一致。selftest 使用模拟提议器，只验证流程。要验证真实调用，请运行上面的 F1 单例，查看 result.json 的 am_calls 和 evaluations。


若目标机已有上一版 10 次包及部分结果，在原目录用原代码运行 python run.py --repeats 20 --out 原结果目录，可复用匹配签名的案例并补齐到 20 次。新包建议在新目录解压。
