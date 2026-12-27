# FEAT-0061 · 复用插值几何并将多物理量网格分块写入磁盘

[English](en.md)

## 目标

在不同物理量和网格块之间复用 [FEAT-0060](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0060/zh-CN.md) 的空间计算。让现有可视化与存储接口支持超大规模的笛卡尔目标网格。

## 验收标准

- [x] 同一实测场景的多个字段、采样及切片复用一次 DTFE 剖分和定位树。几何仅属于当前源，与可变列数据分离，不进入签名。
- [x] 每批只求一次权重，同时计算多个标量与质量密度。独立保留单位和缺失值。可选 C++ 归约与参考回退保持一致。
- [x] 逐个 xyz 块写成完整的 HDF5 产品，无需分配整个目标网格。每列质量在全域逐个源点守恒，覆盖无采样支撑、有限边界、周期接缝与不等体素。
- [x] 保持单列行为，支持可重放多列 VolumePlan、已有 Post 操作、HDF5Storage 与局部读取。验证写入失败不会替换已有产品。

## 验证

统计构网与查询次数，对比分列和联合计算，并核验内存、临时磁盘缓存与重算三条路径。运行完整测试、参考回退、原生测试及文档检查。

## 结果

[PR #103](https://github.com/wx-ys/pynbody-extras/pull/103) 于 2026-12-23 合并（`890e34d`）。[验证记录](handoff.md)

[可视化指南](../../../pynbodyext/viz/README.zh-CN.md#复用网格并分块写入多物理量)给出实测网格复用、多物理量选择和 HDF5 分块体数据的局部读回示例。[快照核验脚本](../../../benchmarks/compare/viz_snapshot_mesh.py)对比分列与联合采样，同时核对内存网格与磁盘网格的质量积分。源网格和逐源工作数组仍需放入内存。

见 [ADR-050](../../adr/0050-shared-mesh-grids.md) 与[交接记录](handoff.md)。
