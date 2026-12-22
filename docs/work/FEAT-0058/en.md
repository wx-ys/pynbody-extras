# FEAT-0058 · Galaxy tracking, keyframes, tiled views, wide cameras and mesh diagnostics

[简体中文](zh-CN.md)

## Goal

Following #99, implement camera keyframes, phases 4–6 of the ArepoVTK comparison and automatic follow shots through the public viz workflow. Retain the meaning of physical maps and stored camera recipes.

## Acceptance criteria

- [x] Interpolate keyed poses in physical time with explicit easing, stable orientations and exact endpoints. Track a galaxy through a SubLink branch, Study measurements or identified particles. Preserve gaps, direction of time and periodic motion.
- [x] Phase 4. Stream global detector tiles to HDF5 with completion tracking, checked resumption and full Observation reconstruction. Preserve full source geometry and cross-tile stellar light.
- [x] Phase 5. Add panorama and fisheye projections with pixel validity, solid angles and optional C++ direction calculation. Verify seams, poles, masks and replay.
- [x] Phase 6. Inspect cell boundaries, individual rays, scalar profiles and reconstruction differences. Work on separate diagnostic values. Check periodicity, finite masks and original map ownership.
- [x] Check native and fallback results, the signed observation path, Database and HDF5 replay, tests and bilingual documentation.

## Scope

Use physical kpc and Gyr. No interpolation of missing simulation states, implicit conversion of snapshot numbers to physical times, or inference of object identity from array order. Mesh diagnostics do not replace the conservative physical integrator.

## Verification

See [ADR-047](../../adr/0047-tracking-and-detector-products.md) and [handoff](handoff.md). Write failing tests first and compare against independent views, analytic geometry and existing time series.

## Outcome

Implemented the [public workflow](../../../pynbodyext/viz/README.md#camera-keys-and-galaxy-tracking), [tracking example](../../../examples/viz_tracking.py), [movie](../../../examples/viz_tracking_movie.py) and [AGORA diagnostics](../../../examples/viz_mesh.py). Natural-neighbor and tetrahedral scalar interpolation remain [research probes](../../../benchmarks/compare/viz_reconstruction.py). See the [verification record](handoff.md). Merged in [#100](https://github.com/wx-ys/pynbody-extras/pull/100) at `1120f53`.
