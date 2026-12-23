# FEAT-0071 · 混排 RGB 图像和标量面板并连接跨轴标注

[English](en.md) · [议题 #124](https://github.com/wx-ys/pynbody-extras/issues/124) · [ADR-056](../../adr/0056-simulation-imaging-and-figures.zh-CN.md)

## 范围

绘制从宇宙学模拟盒到中心星系的六面板图。保留标量 ImageData 与已有测量、相机和导入约定。
每面板独立相机、动画和 SPH 算法的修改留待后续。

## 验收标准

- [x] 两个面板入口支持均匀采样的 RGB 和 RGBA，校验字节与归一化浮点通道。RGB 不参与标量色标拟合和色条绑定。
- [x] 保留原生坐标轴、拼图布局、坐标、标签、物理标注、局部放大和标量叠加。
- [x] 连接同一布局不同轴上的矩形相对角点或两圆外公切点。绘图时更新几何关系，支持移除连线。
- [x] 提供可直接运行的合成数据六面板示例、可选快照测量、缓存回放和双语指南。

## 验证

用 Agg 和文件导出核对几何与色标。使用本地单快照测量结果验证示例。运行仓库检查和全量测试。见[交接记录](handoff.md)。

## 结果

[PR #125](https://github.com/wx-ys/pynbody-extras/pull/125) 在两个面板入口中加入了
`RGBImage` 和 `PanelGrid.connect`。[六面板示例](../../../examples/zoom_panels.py)
支持合成数据、[模拟快照测量](../../../examples/_zoom_maps.py)和缓存回放。
[使用指南](../../observation_panels.zh-CN.md)介绍标量叠加、独立视角和跨面板标注连线。
