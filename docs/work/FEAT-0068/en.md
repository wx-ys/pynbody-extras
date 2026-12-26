# FEAT-0068 · Separate numerical imaging and compose registered Matplotlib panels

[简体中文](zh-CN.md) · [ADR-056](../../adr/0056-simulation-imaging-and-figures.md) · [Issue #118](https://github.com/wx-ys/pynbody-extras/issues/118)

## Scope

Implement the approved decision in stages. Keep one numerical implementation and
one display adapter. The maintainer permits breaking old implementation paths.
Move the corresponding implementation scans and patch targets with their owners.

## Acceptance criteria

- [x] Capture baseline recipe identities, stored products, imports and pixel coordinates.
- [x] Extract calculator-free layouts, shared colour groups, annotations and insets. Preserve explicit axes and separate display zoom from measured detail.
- [x] Move numerical image and volume modules to `imaging`. Keep Matplotlib and `plot` unloaded through scalar observation, numerical processing and portable RGB replay.
- [x] Connect calculator, physical measurements, storage and `viz` to these owners. Verify actual deferred import edges and one image registry.
- [x] Unify edgeless pixel centres at `i + 0.5`. Preserve explicit bounds, uneven grids and the distinction between detector and array order.

## Verification

Check orthographic registration, incompatible frames, redraw without tracing, changing units, grouped normalization, plugin registration, numerical parity and storage reopening. Run the repository checks and full suite. See [handoff](handoff.md).

## Outcome

[PR #119](https://github.com/wx-ys/pynbody-extras/pull/119) merged on 2026-12-23 (`bdb3692`). [Verification](handoff.md)

- [Numerical imaging](../../../pynbodyext/imaging/README.md) owns array operations and
  volume rendering. `calculate.bins` retains membership, direct SPH, requests,
  calculator dependencies and measurement records. `viz` still adapts simulation
  sources, observations, storage and cameras.
- The [panel guide](../../observation_panels.md) and [synthetic disc](../../../examples/imaging_panels.py)
  compare grouped colour bars, display zoom and new rays. `plot.panels.draw` works
  independently. Supply observations from the same source and frame. Only
  orthographic cameras support rectangular subviews.
- Replace numerical paths such as `plot.image.data` and `plot.image.ops` with
  their `imaging.image` counterparts, and `plot.volume.*` with `imaging.volume.*`.
  Import `viz` from `pynbodyext` and call `viz.panels`. Common package exports
  remain available. Historical Python pickles have no compatibility guarantee.
- Edgeless rasters and composites use integer boundaries. For the previous
  standalone convention pass `extent=(-0.5, nx-0.5, -0.5, ny-0.5)` to
  `image.display.imshow`. Uneven scalar grids keep true edges. Uneven RGBA
  composites use pixel coordinates by default.
