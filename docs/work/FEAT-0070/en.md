# FEAT-0070 · Partition registered maps on one axes and place inset colour bars

[简体中文](zh-CN.md) · [Issue #122](https://github.com/wx-ys/pynbody-extras/issues/122) · [ADR-056](../../adr/0056-simulation-imaging-and-figures.md)

## Scope

Show several measured scalar fields on one detector. Keep camera checks in `viz`,
display in `plot.panels` and page layout separate. Leave SPH performance for later.

## Acceptance criteria

- [x] Accept top-to-bottom templates and arbitrary native pixel labels. Validate names, registration and scales before drawing.
- [x] Keep measured values, camera registration, separate scalar artists, full-field limits and caller-owned axes.
- [x] Reuse Panel annotations. Attach colour bars to actual artists using axes-relative bounds or a separate native axes.
- [x] Ship a four-field box and several alternative layouts. Run without a snapshot and support replay of real measurements.

## Verification

Exercise the plotting and visualization entry points under Agg, including invalid inputs and both example scripts. Compare the real box masks and scales with the supplied example, run repository checks and the full suite. See [handoff](handoff.md).

## Outcome

[PR #123](https://github.com/wx-ys/pynbody-extras/pull/123) exposes `viz.partition` and
`plot.panels.partition`. The [box](../../../examples/box_plot.py) and
[layout comparison](../../../examples/partition_layouts.py) reuse the same four measurements.
The [guide](../../observation_panels.md) explains templates, pixel labels, native axes and inset bars.
