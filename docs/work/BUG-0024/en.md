# BUG-0024 · Preserve Sibson cell partitions and tolerate gravity roundoff across compilers

[简体中文](zh-CN.md) · [Issue #133](https://github.com/wx-ys/pynbody-extras/issues/133)

## Context and reproduction

[Run #32](https://github.com/wx-ys/pynbody-extras/actions/runs/51525766466)
on `36f0446` failed eight packed direct-gravity comparisons on both Ubuntu and macOS.
The largest reported relative difference was 3.69e-14 or less. Ubuntu also failed
nine native Sibson tests with `ValueError: Unresolved Sibson cell overlap`.
See the [handoff](handoff.md) for the compiler experiment.

## Goal

Allow small double-precision rounding differences between the packed and dense
gravity paths. Keep the geometry and volume checks of [ADR-049](../../adr/0049-periodic-mesh-memory.md).
Keep the solver, public interfaces and storage unchanged.

## Acceptance criteria

- [x] Compare packed accelerations and potentials with dense doubles in target order
  at `rtol=1e-13` and `atol=1e-12`. Require finite float64 results with the expected
  shape. Preserve the existing ownership checks.
- [x] Verify a periodic clipping regression against independent SciPy cell volumes.
  Retain the relative partition limit of 1e-9 before normalization.
- [x] Check bounded and periodic interpolation, translated queries, the 108 geometries,
  grid storage and slices. Run the repository checks and the manual cross-platform workflow.

## Outcome

The 108 geometry cases and Windows suite passed. [Run 33](https://github.com/wx-ys/pynbody-extras/actions/runs/51543464376) passed on Ubuntu, macOS and Windows with PostgreSQL coverage.

[PR #134](https://github.com/wx-ys/pynbody-extras/pull/134) merged on 2026-12-24 (`d43a4b8`). [Verification](handoff.md)
