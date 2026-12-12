# TASK-0005 · 对照 HTML 渲染分发逻辑并保留各自输出规则

[English](en.md) · [TASK-0004](../TASK-0004/zh-CN.md) · [交接记录](handoff.md)

## 背景

`core/calculate/display.py` 中的两个 `block` 方法分发相同类型的内容。Notebook 与受限 HTML 渲染器各有输出限制。

## 验收与验证

- [ ] 以 `tests/test_display_styles.py` 为起点，固定自定义节点、转义文本、嵌套详情及禁用标签在两种模式下的输出。
- [ ] 对照评审统一分发的方案。两种模式仍分别控制标签与转义。Filter 和 Property 参数解析另行评审。
