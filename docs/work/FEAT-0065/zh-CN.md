# FEAT-0065 · 统一分箱、SPH 与视线的加权统计查询

[English](en.md)

## 目标

按 P6 至 P9 解决 [FEAT-0064](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0064/zh-CN.md) 合并后的复核问题。见 [ADR-054](../../adr/0054-weighted-query-contract.md)。此前 SPH 均值与弥散的支撑范围不同，含点号的字面字段在回读时还可能覆盖变换结果。

## 验收标准

- [x] P6。默认使用一致的 SPH 网格中心取样。通过显式 `sampling="pynbody"` 保留上游渲染器对照。规范长度单位，稳定归约，检查缺测、掩码与极端权重。
- [x] 公开归一化统计拒绝负输入权重，包括正负抵消的情况。用全零权重检查零支撑。保留有符号加总、重建段内正权支撑和底层数值契约。修复累计分布跳点和穿零边界。
- [x] P7。共用查询标记与别名，回放时区分字面字段和变换结果，统一直接投影的校验，支持常用矩与极值。
- [x] P8。保留历史插值，粒子查询增加显式逆分布分位数和独立的持久化身份。
- [x] P9。批量复用矩计算、邻居枚举与分位数排序。测量原生多分位点路径并对照参考实现。

## 验证

运行解析回归、回放、原生检查、仓库检查与全量测试。在版本控制外使用缩放模拟快照的相同射线和有效权重对照。

## 结果

[PR #107](https://github.com/wx-ys/pynbody-extras/pull/107) 于 2026-12-23 合并（`0177fd8`）。[验证记录](handoff.md)

参见[粒子指南](../../../pynbodyext/calculate/bins/README.zh-CN.md#比较加权分布)和[相机指南](../../../pynbodyext/viz/README.zh-CN.md#查询沿射线的分布)。回归用例覆盖[查询身份](../../../tests/test_weighted_query_resolution.py)、[合批测量](../../../tests/test_weighted_query_batches.py)、[SPH](../../../tests/test_sph_joint_statistics.py)和[视线阈值](../../../tests/test_sightline_weight_scales.py)。

160,801 条视线的同权同样本逆分布 P16、P50、P84 完全一致。所有射线段等分后，中位数保持不变。单独的空间 SPH 实验保留气体原始坐标，指定等体积球半径作为平滑长。测量结果和本地脚本均保留在版本控制外。
