# FEAT-0060 · 降低周期 DTFE 构网内存并加速自然邻居插值

[English](en.md)

## 目标

让 [FEAT-0059](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0059/zh-CN.md) 支持更大的周期网格。完成 #101 中超时的共线压力测试。

## 验收标准

- [x] 降低大型周期 DTFE 构网实测峰值内存。保持各顶点所连四面体完整、跨边界副本一致、基函数积分为正且合计覆盖一个周期。
- [x] 加快随机三维输入与 201 个共线生成元的精确 Sibson 权重计算。用有限边界、非等边周期盒、平移点、原生成元及独立裁切体积验证。
- [x] 数值热点采用可选 C++ 并保留参考回退。保持现有 viz、Calculator、Post 和存储接口，验证逐个源点的守恒重映射。

## 验证

在独立进程用固定输入对比。计时前检查解析几何与独立副本，运行原生、回退、集成、文档和完整回归测试。在[交接记录](handoff.md)中说明假设与硬件限制。

## 结果

完成[分块构网与紧凑周期查找](../../adr/0049-periodic-mesh-memory.md)、精确条带裁切和一般单元双向裁切。[基准](../../../benchmarks/compare/viz_mesh_scaling.py)中 30 万点的进程峰值由 1,209 MiB 降至 372 MiB，这次构网和查询略慢。108 组压力测试及单独的 16,385 点共线测试通过。计时、误差与限制见[交接记录](handoff.md)。

已合并 [#102](https://github.com/wx-ys/pynbody-extras/pull/102)。几何复用及磁盘分块的后续工作见 [FEAT-0061](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0061/zh-CN.md)。
