# FEAT-0068 · 分离数值成像并组合空间配准的 Matplotlib 面板

[English](en.md) · [ADR-056](../../adr/0056-simulation-imaging-and-figures.zh-CN.md) · [议题 #118](https://github.com/wx-ys/pynbody-extras/issues/118)

## 范围

按已批准的决策分阶段实施，保持唯一的数值实现和绘图适配入口。维护者允许打破旧实现路径。
扫描实现及替换内核的测试要跟随真实定义移动。

## 验收标准

- [x] 记录迁移前的配方身份、存储结果、导入与像素坐标。
- [x] 提取不依赖计算器的布局、共享色标组、标注和插图。保留指定坐标轴，区分显示放大和重新测量局部细节。
- [x] 数值图像与体渲染移至 `imaging`。标量观测、数值处理和已编码 RGB 回放均不加载 Matplotlib 和 `plot`。
- [x] 将计算器、物理测量、存储和 `viz` 接到新实现。核实实际延迟导入边以及图像注册表的唯一性。
- [x] 无边界图像的像素中心统一为 `i + 0.5`。保留显式范围、非均匀网格和探测器与数组的轴序区别。

## 验证

检查正交配准、不兼容坐标系、无追踪重画、单位换算、按组归一化、插件注册、数值一致性和存储重开。
运行仓库检查与全量测试。见[交接记录](handoff.md)。

## 结果

[PR #119](https://github.com/wx-ys/pynbody-extras/pull/119) 于 2026-12-23 合并（`bdb3692`）。[验证记录](handoff.md)

- [数值成像](../../../pynbodyext/imaging/README.zh-CN.md)负责数组及体渲染。
  `calculate.bins` 保留分箱、直接 SPH、请求、计算依赖与实测记录。
  `viz` 仍适配模拟源、观测、存储和相机。
- [面板指南](../../observation_panels.zh-CN.md)和[合成盘示例](../../../examples/imaging_panels.py)
  对比分组色条、原图放大与新射线采样。`plot.panels.draw` 可单独使用。
  传入的观测需来自相同数据源和坐标系。只有正交相机支持矩形子视场。
- 将 `plot.image.data`、`plot.image.ops` 等数值模块改用 `imaging.image` 下的对应模块，
  `plot.volume.*` 改为 `imaging.volume.*`。从 `pynbodyext` 导入 `viz` 后调用 `viz.panels`。
  保留常用包级导出，历史 Python pickle 不保证兼容。
- 无显式边界的单图与合成图采用整数边界。要沿用以前的单图坐标，可将
  `extent=(-0.5, nx-0.5, -0.5, ny-0.5)` 传给 `image.display.imshow`。
  非均匀标量图保留真实边界，非均匀 RGBA 合成图默认使用像素坐标。
