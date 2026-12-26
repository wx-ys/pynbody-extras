# FEAT-0043 · Stream particle profiles, exchange field products and trace adaptive grids and light cones

[中文](zh-CN.md) · [Verification](handoff.md)

## Acceptance criteria

- [x] Read particle columns in bounded slices and merge fixed-bin counts, sums, weighted means and second central moments. Verify block order, size and memory scaling.
- [x] Exchange multiple scalar and vector fields on one geometry, with masks and uncertainties. Validate physical and celestial coordinates, non-square images, velocity axes, multi-HDU FITS and legacy products.
- [x] Construct a 3-D adaptive leaf grid with volume, hierarchy, face neighbors, conservative deposition, sampling, gradients and rays. Check uniform limits, refined interfaces and sparse storage.
- [x] Integrate adjacent snapshot shells in a common angular field, with known source redshift, periodic images, provenance and missing coverage.
- [x] Verify examples, numerical limits, physical units and the full local test suite.

## Scope

Extend scientific measurements and standalone products. Reuse the existing BinAxis, grid, study and observation contracts. Keep the calculation runtime, native code, import layers and database unchanged.

## Outcome

[PR #83](https://github.com/wx-ys/pynbody-extras/pull/83) merged on 2026-12-20 (`1a80fad`). [Verification](handoff.md)

The [runnable guide](../../grids_and_lightcones.md) combines all four groups. Bounded HDF5 reads use explicit field units. Adaptive grids preserve extensive totals at variable resolution. Light cones report missing path lengths and keep the field constant in time within a shell.
