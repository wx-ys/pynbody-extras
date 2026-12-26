# FEAT-0067 · 统一天文绘图的配色配置与来源说明

[English](en.md) · [议题 #116](https://github.com/wx-ys/pynbody-extras/issues/116)

## 目标

让一个项目共用一组显式指定的物理量配色和标注颜色。为每张精选色图记录设计者、获取方式和适用场景。参考 ArepoVTK、Topsy 和 yt 的用法，保留科学数据、录制时的色图名、已有绘图默认值和 Matplotlib 设置。

## 验收标准

- [x] 按 Green 公式复现 ArepoVTK 的 256 色与 206 色 Cubehelix 表，支持反向色图。独立对照 plotbin 的正反向 SAURON 色图。
- [x] 通过 image 可选依赖按需解析 cmyt 原名。未安装 cmyt 时仍能导入核心包并使用其他色图。
- [x] 提供精选色图的来源查询，涵盖 SAURON、周期角和反向名称。支持为物理量和标注设置局部配色并校验配置。
- [x] 检查图像、面板和交互回放。提供可运行的对比示例及中英文配置与署名指南。
- [x] 让 AREPO 示例与交互示例共用 JSON 配色文件，回放保留录制时的速度色图。瓦片、散点图和流线首次绘制时即可解析色图名。

## 验证

先运行针对性测试，逐项对照本地参考表的 RGB 值并检查示例图片。运行仓库检查与完整测试。

## 结果

[PR #117](https://github.com/wx-ys/pynbody-extras/pull/117) 于 2026-12-23 合并（`cc5fc78`）。[验证记录](handoff.md)

[配色与来源指南](../../plot_colors.zh-CN.md)提供了色图目录、[配置文件](../../../examples/colors.json)和[对比示例](../../../examples/viz_colors.py)。两张 Cubehelix 色图的正反向 RGBA 与 ArepoVTK 参考表逐项一致。让 plotbin 先注册后，正反向 SAURON 的 256 个采样点均完全匹配。在 Windows 上使用同一份配置，交互示例回放前后生成的 PNG 逐字节一致。
