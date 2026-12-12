# TASK-0005 · Compare HTML renderer dispatch without changing output policies

[中文](zh-CN.md) · [TASK-0004](../TASK-0004/en.md) · [Handoff](handoff.md)

## Context

Two `block` methods in `core/calculate/display.py` dispatch the same block types. The notebook and restricted HTML renderers enforce different output policies.

## Acceptance and verification

- [ ] Use `tests/test_display_styles.py` and examples with custom nodes, escaped text, nested details and disallowed tags to pin both outputs.
- [ ] Review a shared dispatch against the current implementation. Preserve independent tag restrictions and escaping. Keep Filter and Property parameter resolution outside this change.
