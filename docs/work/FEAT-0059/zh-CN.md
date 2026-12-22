# FEAT-0059 · 面向可视化的自然邻居与 DTFE 插值和质量守恒

[English](en.md)

## 目标

把 #100 中的重建实验扩展为可复用的采样器与可重放的笛卡尔体配方。见 [ADR-048](../../adr/0048-conservative-mesh-interpolation.md)。

## 验收标准

- [x] 在三维空间中按转移体积实现 Sibson 自然邻居插值和 Delaunay 线性插值。检验原点取值、常数场、仿射场、有限边界和周期平移。
- [x] 由质量及相邻四面体体积推导 DTFE 顶点密度。区分点采样与守恒网格重映射。检验非均匀体素、未被采到的源点、跨接缝和零权重情况下的总质量。拒绝对不完整区域套用全域质量。
- [x] 数值热点采用可选 C++ 实现并保留回退路径。检验缓冲区、缺失值、单位和退化输入。
- [x] 接入实测场景、网格切片、Calculator、VolumePlan、View 及现有文件和数据库重放，保持原投影行为。

## 验证

先运行失败测试，再用独立单元体积、四面体积分和端到端投影核验。运行原生与参考路径、打包、静态检查、完整测试和文档检查。

## 结果

已实现[两种插值与守恒重映射](../../../pynbodyext/viz/README.zh-CN.md#自然邻居与-dtfe)。见 [AGORA 对照](../../../examples/viz_interpolation.py)、[周期盒质量实验](../../../benchmarks/compare/viz_reconstruction.py)及[交接记录](handoff.md)。已在 [#101](https://github.com/wx-ys/pynbody-extras/pull/101) 合并。
