# FEAT-0069 · Compose panel mosaics with dedicated colour-bar axes

[简体中文](zh-CN.md) · [Issue #120](https://github.com/wx-ys/pynbody-extras/issues/120) · [ADR-056](../../adr/0056-simulation-imaging-and-figures.md)

## Scope

Compose measured maps with a large left panel and smaller right panels. Keep
layout independent of the observation, detector resolution and scale fitting.
Use the same options in `plot.panels.draw` and `viz.panels`.

## Acceptance criteria

- [x] Support named rectangular spans and empty cells in `mosaic`. Keep repeated fields independent of panel IDs.
- [x] Forward `gridspec_kw` for mosaics and regular grids. Preserve native `axes`, caller limits and labels.
- [x] Place bars in named slots or dedicated native axes using `cbar_axes`. Bind one bar per group to its artist, infer orientation from the slot and keep automatic bars for other groups.
- [x] Reject mixed layout modes, mismatched labels, reused or shared bar axes and conflicting groups before drawing into supplied axes.
- [x] Include a runnable example and bilingual documentation. Check alignment and reuse of measured pixels.

## Verification

Exercise both entry points with Agg. Check scale identity, units, physical aspect,
camera registration and the absence of new rays. Run repository checks and the full suite.
See the [handoff](handoff.md).

## Outcome

[PR #121](https://github.com/wx-ys/pynbody-extras/pull/121) adds the layout options to both entry points.
The [example](../../../examples/panel_mosaic.py) uses one measurement for a large map and two crops,
with a shared horizontal colour bar below them. The [guide](../../observation_panels.md) also shows
how to supply native Matplotlib axes.
