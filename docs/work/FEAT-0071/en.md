# FEAT-0071 · Mix RGB images with scalar panels and connect annotations across axes

[简体中文](zh-CN.md) · [Issue #124](https://github.com/wx-ys/pynbody-extras/issues/124) · [ADR-056](../../adr/0056-simulation-imaging-and-figures.md)

## Scope

Display a six-panel sequence from a cosmological box to a central galaxy.
Preserve scalar ImageData and existing measurement, camera and import contracts.
Leave per-panel cameras, animation and SPH changes outside this item.

## Acceptance criteria

- [x] Support RGB and RGBA on a uniform detector in both panel APIs. Validate byte and normalized floating channels. Keep RGB out of scalar fits and bars.
- [x] Preserve native axes, mosaics, coordinates, labels, physical marks, zoom and scalar overlays.
- [x] Connect rectangles by facing corners and circles by external tangents on different axes in one grid. Update geometry at draw time and support removing the artists.
- [x] Include a runnable synthetic six-panel example, optional snapshot measurement, cached replay and paired guides.

## Verification

Check geometry and scales with Agg and exports. Verify the example against the local single-snapshot measurements. Run the repository checks and full suite. See [handoff](handoff.md).

## Outcome

[PR #125](https://github.com/wx-ys/pynbody-extras/pull/125) adds `RGBImage` and
`PanelGrid.connect` to both panel entry points. The [six-panel example](../../../examples/zoom_panels.py)
supports synthetic data, a [snapshot measurement](../../../examples/_zoom_maps.py) and cached replay.
The [guide](../../observation_panels.md) covers scalar overlays, independent views and connecting annotations.
