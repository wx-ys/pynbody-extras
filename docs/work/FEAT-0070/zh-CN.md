# FEAT-0070 · 在同一坐标轴分区显示配准图像并放置内嵌色条

[English](en.md) · [议题 #122](https://github.com/wx-ys/pynbody-extras/issues/122) · [ADR-056](../../adr/0056-simulation-imaging-and-figures.zh-CN.md)

## 范围

在同一探测器上展示多个实测标量场。`viz` 负责相机检查，`plot.panels` 负责显示，页面布局独立处理。SPH 性能优化留待后续。

## 验收标准

- [x] 支持从上往下的模板和任意原生像素标签。绘制前验证名称、配准和色标。
- [x] 保留测量值、相机配准、各层独立绘图对象、全图色限和调用方的原生坐标轴。
- [x] 复用 Panel 标注。通过轴相对位置或独立原生轴将色条绑定到实际绘图对象。
- [x] 提供四物理量模拟盒和多种分区示例，支持无快照运行和真实测量结果回放。

## 验证

在 Agg 下测试绘图和可视化入口、无效输入及两个示例。对照用户提供的示例检查真实模拟的分区与色标，运行仓库检查和全量测试。见[交接记录](handoff.md)。

## 结果

[PR #123](https://github.com/wx-ys/pynbody-extras/pull/123) 提供 `viz.partition` 和
`plot.panels.partition` 两个入口。[模拟盒](../../../examples/box_plot.py)与
[布局对比](../../../examples/partition_layouts.py)复用同一组四个测量结果。
[使用指南](../../observation_panels.zh-CN.md)介绍了模板、像素标签、原生坐标轴和内嵌色条。
