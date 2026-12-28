# TASK-0032: 预计算 Fast LIC 插值权重并向量化流线回放

[English](en.md) · [FEAT-0079](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0079/zh-CN.md)

## 背景

在固定探测器上换噪声或卷积核时，Fast LIC 可以复用流线。

## 目标

降低回放耗时，保持原 C++ 实现的精度和像素累加顺序。

## 实际行为

PR #153 存储双精度坐标。每次回放都会重新定位网格、计算双线性插值权重，并累加由几何决定的像素命中权重。

## 期望行为

复用插值数据，在支持的处理器上以 SIMD 并行处理独立数值。保留可移植的标量实现。

## 复现方式

```python
import numpy as np
from pynbodyext.imaging.image import LICCache, line_integral_convolution as lic

u = np.ones((48, 64))
cache = LICCache()
a = lic(u, 0 * u, method="fast", cache=cache, seed=1)
b = lic(u, 0 * u, method="fast", cache=cache, seed=2)
```

## 非目标

此次不修改物理投影、其他 LIC 算法或序列化配方。

## 验收标准

- [x] 用有序原生批处理核对标量与向量化回放，覆盖掩膜、边界、尾部、新噪声与两种核。
- [x] 所有持有的数组计入缓存预算，验证精确容量边界。
- [x] 使用 PR #153 的 Halo 274 投影，报告用时、常驻缓存、进程内存与图像误差。
- [x] 无损压缩 SIMD 版本的流线缓存，减少像素累加时的工作内存。
- [x] 分区后仍保持每个像素上重复命中的累加顺序。用同一组图像对比新实现和上一版 SIMD 在一、二、四线程下的表现。

## 设计说明

沿用 ADR-038 的原生数组边界。借用的纹理仅在调用期间使用，不修改无关运算的编译选项。

## 测试计划

重建扩展，验证标量和 SIMD 路径，检查文档并运行全量测试。

## 结果

[使用指南](../../line_integral_convolution.zh-CN.md)说明了 SSE2 和标量路径及缓存容量的估算。第一轮实验中，对 Halo 274 快照 099 的 640 × 480 气流投影，Hann 核的缓存命中耗时中位数从 22.71 ms 变为 18.36 ms，缓存常驻内存从 35.5 MiB 变为 45.5 MiB。在验证机器上，1,500 次测量的数组均与对照一致。

后续优化保留两个插值分数，用一个字节编码网格位移和标记。每 64 条流线分为一组，大批次回放时最多分为四个互不重叠的像素区域。重新测量首版 SIMD 和优化版，同一气流图的公开接口缓存命中时间从 18.11 ms 降至 15.00 ms，常驻缓存从 45.50 MiB 降至 40.00 MiB。公开接口和原生回放在所测线程数下都与对照逐位一致。原生回放耗时在不同进程间存在波动。实验口径见[交接日志](handoff.md)。

## 待决问题

无。[PR #155](https://github.com/wx-ys/pynbody-extras/pull/155) 记录了验证结果。
