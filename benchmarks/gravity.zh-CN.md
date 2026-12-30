# 引力精度与成本

[English](gravity.md) · [性能测量](README.zh-CN.md) · [引力指南](../pynbodyext/gravity/README.zh-CN.md)

## 复现实验

先构建原生扩展，创建输出目录，在仓库根目录运行。输出文件名需未被占用。
全部实验使用合成数据，无需快照、网络或数据库。

```sh
uv run --no-sync python benchmarks/compare/gravity_solvers.py --sizes 10000 --queries 256 --threads 4 --methods direct tree fmm p3m treepm fmmpm --theta 0.35 0.5 0.7 --orders 3 5 --mesh 48 80 --assignment pcs --repeats 5 --output .cache/gravity-front.jsonl
uv run --no-sync python benchmarks/compare/gravity_frontier.py .cache/gravity-front.jsonl --phase warm --budget 0.001 --output .cache/gravity-front.csv --plot .cache/gravity-front.pdf
```

[测量脚本](compare/gravity_solvers.py)为每个配置启动一个解释器，计时排除解释器
启动和参考解。参考解在独立进程求值，使用相同的测点及固定的源行样本。
用 `--help` 查看可扫描参数。[报告脚本](compare/gravity_frontier.py)为每个配置
写出一行。标有 `front=True` 的行在组内没有精度相同或更高且耗时更短的竞争者，
完全并列时保留一个代表。`within_budget` 检查指定误差统计量是否在上限内。
PDF 每组一页。

- 默认比较加速度相对误差的第 99 百分位。也可指定 `--scale absolute`、
  `--statistic max`、`--quantity potential`，测量时加 `--tidal` 后也可比较
  `--quantity tidal`。标量用差的绝对值，向量用欧氏范数，矩阵用 Frobenius 范数。
  JSON 保留中位数、95 与 99 百分位、最大误差及全体 L2 范数之比。
- 取 $G=M=L=1$。参考量模长不超过 $10^{-12}\max(1,\max_i |y_i|)$ 的点计入
  `near_zero_absolute` 和全体绝对误差，从相对误差样本中排除。均匀点阵的净力
  处处接近零，相对误差缺少物理意义。
- 隔离不同边界、力核、纯网格密度、样本、硬件和线程数。纯 PM 对平滑密度求解，
  与 Ewald 的偏差包含力核差异。小样本有强抵消时可用
  `--reference-summation compensated`。单次相互作用的局部容差不能保证长尾分位数。
- `--phase cold` 计入排序、复制、准备和首次查询。`warm` 取固定场多次查询的
  耗时中位数，`self` 对已准备的场做一次全粒子求值。脚本检查固定测点重复结果
  完全相同。全粒子计算还给出质量加权净力及其模长占各粒子受力模长之和的比例。
  对称点阵上该比例容易误导。
- 峰值以 MiB 表示，包含测量进程的解释器、输入、原生内存、FFT 工作空间和
  存活的结果。JSON 还记录各阶段结束前的累计峰值。独立的参考解进程未计入。
  全粒子默认上限为十万，直接求和为一万，无网格倒空间求和为两千。缺失的时间
  表示未测量。
- 无关的 BLAS 线程池限制为单线程。`--threads` 指定原生线程上限，
  `--fft-workers` 可另设 FFT 线程数。复测时固定 CPU、指令集、库版本和负载。
  跨版本监测可用 [ASV 基准](bench_gravity_solvers.py)，在固定场接口引入前的版本
  跳过该项测量。

## 网格方向与静态场轨道

[Deserno 与 Holm（1998）](https://arxiv.org/abs/cond-mat/9807099) 比较了傅里叶求导和
对赋值函数解析求导，包括对动量漂移的影响。此处在固定源的引力格林函数上检验这两种策略。

[插值测试](../tests/test_gravity_derivatives.py)把单位点质量放在单位立方体的
一个面附近。网格为 $48^3$，分裂尺度为 1.25 格。沿 67 条射线分别取 11 个半径，
从 0.4 到 11.1 倍分裂尺度，越过渐消区和截止半径。每条射线上分别扣除周期参考值，
保留参考解中实际存在的立方点阵各向异性。下表对 737 个测点取第 99 百分位。
第二项误差为 $|a+\nabla\Phi|/|a_{\mathrm{ref}}|$，使用步长 $10^{-7}$ 的中心差分。

| PCS 网格 | 相对 Ewald 的力误差 | 势梯度残差 |
|---|---:|---:|
| 谱梯度 | 4.40e-4 | 1.44e-3 |
| 谱梯度，交错 | 1.75e-5 | 1.36e-4 |
| 插值势求导 | 1.26e-3 | 9.68e-10 |
| 插值势求导，交错 | 1.29e-4 | 8.93e-10 |

独立的时间步长实验在 16 kpc 周期盒中固定一个 $10^{10}$ 太阳质量的 P³M 源，
每轴 48 格，样条软化半径 80 pc。用四阶对称积分器跟踪同一测点 48 Myr。
插值势求导时，能量极差除以初始能量绝对值，从 40 步的 6.97e-4 降至 160 步的
1.22e-5 和 320 步的 1.97e-6。相同单网格上的谱梯度方案下该能量比值约为 7e-4。
请单独检验空间分辨率。这里仅测量一个合成周期模型中的一条轨道，在近似势中
能量变化很小也不能保证力误差很小。
