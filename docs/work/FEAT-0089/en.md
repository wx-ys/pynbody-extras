# FEAT-0089 · Composable grid measurements and isolated per-bin calculations

## Goal

Implement the owner's B + A3 + B3 + C1 choice. Query and Calculator are first-class clients of common measurements. Keep axis specifications internal. No obligation to support historical API layouts. Preserve scientific distinctions and pinned data.

## Reproduction

At fb5f20f a star-filtered x composed with y counts gas. A shifted per-bin sum changes later bins. Single precision positions can disagree on photometry and spherical membership. Two spin columns plus a Property can repeat the same computation. Hot gas mass requires electron density. Detached selection rejects calculators.

## Acceptance criteria

- P0 reject ambiguous axis scopes, isolate per-bin execution including failure paths.
- P1 align fixed radial membership across precision and units. P2 separate geometry and particle input contracts.
- P3 share equivalent grouped science with mutation isolation. P4 read CGM fields on demand.
- P5 support named selection, explicit per-bin Calculator projection, signatures, archival and replay.
- P6 verify examples, discovery, typing, bilingual guidance, performance and full regression gates.

## Design notes

See [ADR-081](../../adr/0081-composable-grid-measurements.md). Review science, cache equivalence and public interfaces before integration.

## Outcome and review

P0–P6 implemented and verified in [PR #177](https://github.com/wx-ys/pynbody-extras/pull/177).

- P0 and C1 use one executor, resolve bound geometry separately, reject scoped axes in a product and restore nested reversible transforms. A live grid detects a changed pynbody transformation before new particle reads. The guard cannot detect arbitrary in-place edits.
- P1 uses native coordinates for fixed radial membership. Only the projection of velocity uses the geometric norm. Explicit edges already in the destination unit bypass conversion. A unit divided by itself could previously shift a midpoint by one ULP.
- P2 gives measurements borrowed particle inputs or geometry only. Iterating ellipsoids can skip the initial spherical assignment. A named or recorded grid and eager requests preserve their execution lifecycle.
- P3 shares equivalent spin, rotation, tracer, anisotropy, Fourier, abundance and annular lensing calculations. Invalidated grids, different frames, components, gravity or settings cannot share incompatible products. P4 shares temperature phase labels and loads the fields of requested CGM moments.
- P5 gives plans and live grids named selection and scalar Calculator projections. The original query or digest, fill policy, units and labels survive replay and storage. Integer fills preserve large IDs. Lossy promotion fails explicitly. Fixed-shape numerical arrays remain available through live apply.
- P6 includes paired usage and migration guides, updated discovery and typed examples. See [the regression tests](../../../tests/test_grid_selection.py) and [benchmark](../../../benchmarks/compare/grid_measurements.py).

### Scientific checks

Compared original, uncentred Gadget coordinates to the native field, using 40 bins. Exact-edge tests used the nearest actual particle at each quantile, with a closed final stellar bin and a half-open final gas shell. Fractions refer to the total mass of each family and include transitions out of the grid.

| Sample and old measurement | Linear grid, changed rows | Quantile grid, changed rows | Quantile grid, affected mass |
| --- | ---: | ---: | ---: |
| Gadget 1, projected photometry | 2 | 24 | 0.146637% |
| Gadget 1, spherical photometry | 1 | 19 | 0.116087% |
| Gadget 1, directional gas | 1 | 25 | 0.042374% |
| Gadget 1, original spherical radius conversion | 2 | 41 | 0.071852% |
| Gadget 3, spherical photometry | 0 | 4 | 0.019817% |
| Gadget 3, directional gas | 0 | 3 | 0.001738% |

The first sample contained 16,367 stars and 56,557 gas particles, the second 20,341 stars and 172,955 gas particles. Corrected fixed memberships matched the reference. The largest absolute gas flux discrepancy divided by the largest absolute reference flux was below 2e-16. These are checks of edge semantics, with no inference about actual halo centres or physical flows. Preserve pinned measurements and recompute affected quantities from the same particles.

### Performance and verification

Compared fb5f20f and this branch on the same machine, after the tests stopped. Used the same Python interpreter, one thread, 200,000 particles per family, 40 bins, float32 positions and an exact boundary case. Ran the baseline, branch, branch and baseline in separate processes. Times in ms are the mean of two 11-run medians. Peak MiB are separate tracemalloc measurements from the first pair and exclude allocations the tracer cannot observe.

```powershell
uv run --no-sync python benchmarks/compare/grid_measurements.py --source . --particles 200000 --repeats 11
```

Change `--source` to the comparison checkout. The script reports calls and discrepancies separately from timings.

| Measurement | Baseline ms | Branch ms | Baseline MiB | Branch MiB |
| --- | ---: | ---: | ---: | ---: |
| Spin selection | 37.75 | 35.58 | 31.15 | 31.15 |
| Independent spin branches | 71.55 | 70.26 | 34.45 | 34.45 |
| Shared spin branches | 38.87 | 38.12 | 31.17 | 31.17 |
| Shared branches and SpinProfile | 66.19 | 40.43 | 31.22 | 31.17 |
| Hot CGM mass | 35.93 | 19.10 | 24.66 | 10.92 |
| Directional gas | 25.98 | 24.89 | 20.06 | 15.48 |
| Radial transport | 20.13 | 22.98 | 13.96 | 13.96 |
| Stellar photometry | 97.01 | 106.05 | 12.13 | 10.41 |

The shared grid plus SpinProfile went from two spin evaluations to one. Independent branches still assign particles twice. Hot mass dropped three unrelated gas reads. Transport validates native membership separately from velocity projection. Photometry groups rings independently of the full light curve. These costs accompany a 14% and 9% increase respectively. In the boundary case the maximum absolute flux discrepancy went from 8 to 1.59e-11 Msol/Gyr. Two mismatched directional shells and two mismatched photometry rings went to zero. Timing changes depend on the sample and hardware.

The final full suite reported 9,343 passed, 11 skipped because the managed environment lacked pandas, 4 warnings. All 101 tests in the six affected files passed using the existing optional pandas from the main checkout, including the 11 skipped tests. The 74 data or slow cases passed separately. The fast run caught a stale guide catalogue while the examples were being edited. Regenerated it, reran the affected checks and verified the entire suite on the final sources. Both typing checks, lint, package boundaries, version, lock, routes, discovery and documentation checks passed. Stored observations are unchanged.

The owner requested integration after the live-grid API check. Both grid.star[total] and grid.star["vz.mean@mass"] were verified on the base and feature branches. With fixed edges, plan execution on sim.star gave the same values. Equal-count edges depended on whether all particles or only stars defined the grid.
