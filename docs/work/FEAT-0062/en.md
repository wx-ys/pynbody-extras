# FEAT-0062 · Inspect AREPO regions and compose quantitative observation panels

[简体中文](zh-CN.md)

## Goal

Turn repeated steps in a zoom snapshot analysis into reusable measurements and diagnostics. Keep yt optional as an external reference. Preserve existing scientific units, detector orientation and replay. See [ADR-051](../../adr/0051-observation-diagnostics.md).

## Acceptance criteria

- [x] Inspect split AREPO input before reading columns. Select physical spheres and boxes in chunks with periodic boundaries, constant masses, exact IDs and explicit stellar, wind and tracer handling.
- [x] Share ray segments for extrema, peak depth, effective weight and stable dispersion with existing maps. Preserve units and previous signatures. Reject unsupported reconstructions explicitly.
- [x] Compose measured panels with physical annotations, particles, vector layers and pixel to ray inspection. Redrawing must not change scientific data or rerun projections.
- [x] Inspect transfer coefficients and reference path transmission against a sampled field distribution. Adapt measured adaptive leaves to shared camera observations with explicit clipping and periodicity.
- [x] Inspect stored tiled maps by field and window, preserving global pixel positions and edges. Support multiple display resolutions without treating reduced colors as measurements.

## Verification

Run analytical and malformed-input tests, compare direct and shared observations, trace actual HDF5 selections, exercise the public APIs on a split zoom snapshot and run the repository checks. Use synthetic fixtures in CI.

## Outcome

[AREPO input](../../arepo.md) and [observation panels](../../observation_panels.md) document the region and figure workflows.

[PR #104](https://github.com/wx-ys/pynbody-extras/pull/104) merged on 2026-12-23 (`a3c5468`). [Verification](handoff.md)
