# FEAT-0068 · Separate numerical imaging and compose registered Matplotlib panels

[简体中文](zh-CN.md) · [ADR-056](../../adr/0056-simulation-imaging-and-figures.md) · [Issue #118](https://github.com/wx-ys/pynbody-extras/issues/118)

## Scope

Implement the approved decision in stages. Keep one numerical implementation and
one display adapter. The maintainer permits breaking old implementation paths.
Move the corresponding implementation scans and patch targets with their owners.

## Acceptance criteria

- [ ] Capture baseline recipe identities, stored products, imports and pixel coordinates.
- [ ] Extract calculator-free layouts, shared colour groups, annotations and insets. Preserve explicit axes and separate display zoom from measured detail.
- [ ] Move numerical image and volume modules to `imaging`. Keep Matplotlib and `plot` unloaded through scalar observation, numerical processing and portable RGB replay.
- [ ] Connect calculator, physical measurements, storage and `viz` to these owners. Verify actual deferred import edges and one image registry.
- [ ] Unify edgeless pixel centres at `i + 0.5`. Preserve explicit bounds, uneven grids and the distinction between detector and array order.

## Verification

Check orthographic registration, incompatible frames, redraw without tracing, changing units, grouped normalization, plugin registration, numerical parity and storage reopening. Run the repository checks and full suite. See [handoff](handoff.md).
