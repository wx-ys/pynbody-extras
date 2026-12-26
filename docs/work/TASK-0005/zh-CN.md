# TASK-0005 · 对照 HTML 渲染分发逻辑并保留各自输出规则

[English](en.md) · [TASK-0004](../TASK-0004/zh-CN.md) · [交接记录](handoff.md)

## 背景

原先 `core/calculate/display.py` 中的两个内置渲染器各自重复了内容块的分发和遍历。Notebook 与受限 HTML 渲染器各有输出限制。

## 验收与验证

- [x] 以 `tests/test_display_styles.py` 为起点，固定自定义节点、转义文本、嵌套详情及禁用标签在两种模式下的输出。
- [x] 对照评审统一分发的方案。两种模式仍分别控制标签与转义。Filter 和 Property 参数解析另行评审。

## 设计决定

两个内置渲染器从私有类 `_BlockDispatch` 继承 `block` 和 `blocks`。
按原有顺序使用 `isinstance` 可以识别内容块的子类，并调用渲染器各自的方法，
包括子类重写的方法。按精确类型查表会漏掉这些子类。移除公共实现后，
两种样式又需要分别维护分发顺序和未知内容块的异常处理。

每种样式仍自行决定是否渲染分节正文。简洁模式仅列出嵌套详情的属性名，
无需构造隐藏的报告。富文本模式可以展开详情。第三方注册的渲染器仍只需
实现 `card`。输出对照和回归测试见[交接记录](handoff.md)。

## 结果

两种 HTML 样式共享块分发，保留各自的转义规则，见 [ADR-031](../../adr/0031-replay-and-display-boundaries.md)。

[PR #64](https://github.com/wx-ys/pynbody-extras/pull/64) 于 2026-12-16 合并（`21ae176`）。[验证记录](handoff.md)
