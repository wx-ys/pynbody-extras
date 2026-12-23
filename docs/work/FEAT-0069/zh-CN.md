# FEAT-0069 · 用拼图布局组合面板并独立放置色条

[English](en.md) · [议题 #120](https://github.com/wx-ys/pynbody-extras/issues/120) · [ADR-056](../../adr/0056-simulation-imaging-and-figures.zh-CN.md)

## 范围

将实测图像排成左侧一张大图、右侧几张小图。布局与观测、探测器采样及色标拟合互相独立。
`plot.panels.draw` 和 `viz.panels` 使用相同选项。

## 验收标准

- [x] `mosaic` 支持具名矩形跨格与留白。面板 ID 独立于重复显示的字段。
- [x] 拼图和规则网格均透传 `gridspec_kw`。保留原生 `axes`、调用方的坐标范围和标签。
- [x] `cbar_axes` 可指定具名槽位或专用原生坐标轴。每组绑定一根色条到实际绘图对象，按槽位尺寸确定方向，其他组仍自动放置。
- [x] 在绘入已有坐标轴前拒绝混用布局模式、名称不一致、重复使用或共享坐标的色条轴以及组内冲突。
- [x] 提供可运行示例和双语文档。核验边缘对齐和实测像素复用。

## 验证

用 Agg 测试两个入口。核对归一化对象、单位、物理纵横比、相机配准及不重复追踪射线。
执行仓库检查与全量测试。见[交接记录](handoff.md)。

## 结果

[PR #121](https://github.com/wx-ys/pynbody-extras/pull/121) 已在两个入口加入布局选项。
[示例](../../../examples/panel_mosaic.py) 将同一次测量展示为左侧主图和右侧两张局部放大图，
并在底部共用一根水平色条。[指南](../../observation_panels.zh-CN.md) 也介绍了如何传入 Matplotlib 原生坐标轴。
