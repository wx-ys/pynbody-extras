# FEAT-0064 · Query shared sightline statistics and stabilize physical diagnostics

[简体中文](zh-CN.md)

## Goal

Extend [FEAT-0063](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0063/en.md) with explicit observation queries and resolve the reproducible post-merge findings. See [ADR-053](../../adr/0053-sightline-distributions.md).

## Acceptance criteria

- [x] Reject silent loss of physical units and masked region lengths. Register overlays in physical coordinates, preserve clipped particle styles and show irregular grids, constant images and sparse zooms correctly.
- [x] Recover variance 1 for equal paths with values 10¹⁶ and 10¹⁶+2. Isolate weighted percentile segments across extreme weight ratios and exclude invalid weights.
- [x] Parse named View queries for moments, path integrals, coverage, extrema and decimal percentiles. Preserve existing recipes and reject unsupported transformations, statistics and weights.
- [x] Compute path-weighted RMS, skewness and inverse CDF percentiles on Cartesian, adaptive and Voronoi rays. Include continuous, limited linear fields and positive weight support. Keep each batch on a shared traversal.
- [x] Share ordering for multiple percentiles per field and weight, with optional C++ acceleration and reference parity. Verify units, masks, slicing and replay.
- [x] Compare the implementations on a split zoom snapshot and produce quantitative percentile, width, asymmetry and cross-backend diagnostics outside version control.

## Verification

Use analytic slabs, subdivision, translated fields, clipped affine profiles and real rays. Run the native checks, repository checks and full suite. Keep science data external.

## Outcome

[PR #105](https://github.com/wx-ys/pynbody-extras/pull/105) merged on 2026-12-23 (`7210a8f`). [Verification](handoff.md)

The [query guide](../../../pynbodyext/viz/README.md#query-distributions-along-a-ray) demonstrates the shared syntax. [Numerical tests](../../../tests/test_ray_percentiles_precision.py) and [observation tests](../../../tests/test_sightline_queries.py) preserve interpolation boundaries, clipping, units and replay. The real-data check used 20 independent rays and a separate 128² subdivision comparison. Scientific products remain external.
