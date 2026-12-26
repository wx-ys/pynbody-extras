# TASK-0005 · Compare HTML renderer dispatch without changing output policies

[中文](zh-CN.md) · [TASK-0004](../TASK-0004/en.md) · [Handoff](handoff.md)

## Context

The two built-in styles originally duplicated block dispatch and iteration in `core/calculate/display.py`. The notebook and restricted HTML renderers enforce different output policies.

## Acceptance and verification

- [x] Use `tests/test_display_styles.py` and examples with custom nodes, escaped text, nested details and disallowed tags to pin both outputs.
- [x] Review a shared dispatch against the current implementation. Preserve independent tag restrictions and escaping. Keep Filter and Property parameter resolution outside this change.

## Decision

Both built-in renderers inherit `block` and `blocks` from a private `_BlockDispatch`.
Its ordered `isinstance` checks accept block subclasses and call the renderer's
own handlers, including overrides. A table keyed by exact type would miss those
subclasses. Removing this common code would duplicate the dispatch order and
unsupported-block error in both styles.

Each style still decides whether to render a section body. The simple style lists
nested drill-down names without constructing hidden reports. The rich style can
expand them. A registered third-party renderer still needs only `card`.
The [handoff](handoff.md) records the output comparison and regression tests.

## Outcome

The two HTML styles share block dispatch and retain separate escaping policies under [ADR-031](../../adr/0031-replay-and-display-boundaries.md).

[PR #64](https://github.com/wx-ys/pynbody-extras/pull/64) merged on 2026-12-16 (`21ae176`). [Verification](handoff.md)
