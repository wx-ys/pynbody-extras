# FEAT-0040 · Align measurements, sample fields and measure surfaces and disc dynamics

[中文](zh-CN.md) · [Verification](handoff.md)

## Acceptance criteria

- [x] Align arrays, radial profiles and detached study results across objects and times. Keep coverage, groups, units, receipts and object-level bootstrap or jackknife errors.
- [x] Deposit and sample physical fields using existing Cartesian bins and particle kernels. Test conservation, interpolation and periodic boundaries.
- [x] Connect spatial hierarchies, extract oriented isosurfaces and measure signed transport through triangular surfaces.
- [x] Support chunked multidimensional data, local reads, FITS coordinates and normalized power spectra.
- [x] Use Bin1D for circular speeds, epicyclic frequency, stellar and gas Toomre Q and spherical velocity anisotropy.
- [x] Measure Fourier modes, bar phase, extent and pattern speed on Bin1D annuli.
- [x] Verify analytic cases, physical units, public recipes, saved results and the full local regression suite.

## Scope

Use scientific properties and postprocessors, public bin geometry, particle selections and detached study tables. Preserve the evaluation engine, database, package layers and native interfaces.

## Outcome

[PR #80](https://github.com/wx-ys/pynbody-extras/pull/80) merged on 2026-12-20 (`531b73d`). [Verification](handoff.md)

The [worked example](../../fields_and_dynamics.md) connects all six measurements on one particle sample. It uses existing bin geometry, selections, postprocessors, units and detached results. The calculation engine, database, dependencies and native interfaces are unchanged.
