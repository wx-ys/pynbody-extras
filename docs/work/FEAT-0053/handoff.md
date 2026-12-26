## 2026-12-22 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-22 19:35 +08:00 — Codex @ Windows

- State: review
- Done: [cell moments and stellar rendering](../../conservative_starlight.md) on the shared volume API. Rebuilt the extension with uv inexact sync. The SciPy fallback and C++ path use separate polyhedron constructions.
- Next: human review of [ADR-042](../../adr/0042-conservative-stellar-rendering.md) and native validation on other platforms, following [FEAT-0052](../FEAT-0052/en.md).
- Commands: Windows equivalents of make check and test-all. Ran distribution check, offline lock check, Ruff, both mypy invocations, docs-index, docs-check, pytest, standalone gravity tests with MSVC C++17 and OpenMP, both bilingual snippets and the [real-data example](../../../examples/render_stellar_dust.py). Checked that the two locales use identical code.
- Failing test: new calls initially failed on missing cell_geometry, conservative, population_rgb, dust and example. A limited generator-based slope on an asymmetric slab yielded an integral over 10 for the expected 6. An initial fallback materialized 67,506 half-spaces in a 2,501-site sparse-edge case. Nearest-site checks at the current vertices resolved it. The first suite exposed a stale work index and a Windows temporary-file replacement error. Regenerated the index and reran the checks without relaxing any tests.
- Blockers: none locally. The A1 run is a local cross-check. Repository data tests use the available AGORA and cosmobox fixtures.
- Files: cpp/measurements/voronoi.cpp, plot/volume, the example and guides, six new test modules, ADR-042.
- Env: Windows x64, Python 3.11.15, pynbody 2.8.0, uv 0.13.9, MSVC, Agg and PYTHONUTF8=1. No dependency changes.

### Three-dimensional conservation

The previous fit used values at generators, then clipped individual samples. A generator can be displaced from the volume centroid. The new mode uses the centroid, scales the slope for the entire cell and optionally takes the measured mass as its integral. It performs no detector normalization. The original mode remains the default for compatibility.

- AGORA has 119,065 generators. With four OpenMP threads the native geometry measurement took 2.59 s after index construction in raw code units. Periodic volume sums match the box to displayed precision. Compared with mass divided by stored density, median and maximum relative volume differences were 1.75e−12 and 3.70e−9. Clipping to a nonperiodic box instead left 2,531 cells differing by more than 1e−6.
- Select 2,048 AGORA cells without replacement with NumPy default_rng(145). Reconstruct the vertices independently using SciPy bisector half-spaces. Triangulate each hull around an interior point and integrate the affine field at each tetrahedron centroid. For the old model integrate the positive parts beyond both clipping limits over clipped hulls. Both fits use 12 neighbours. The error metric is the sum of absolute mass residuals divided by the sum of the same particles' masses.

| AGORA reconstruction | Mass-weighted error | Median absolute fractional error | Largest absolute fractional error |
| --- | ---: | ---: | ---: |
| Stored density, constant | 5.23e−12 | 1.79e−12 | 8.74e−10 |
| Limited generator fit | 0.07458 | 0.06185 | 0.60807 |
| Conservative with supplied masses | 2.23e−13 | 8.15e−14 | 5.07e−12 |

- 1,884 of those conservative cells had nonzero slopes. The automated data test repeats the independent integration on a smaller sample. A synthetic test uses a separate 27-image SciPy Voronoi diagram.
- A1 snapshot 010 has 1,151,334 gas sites with single-precision coordinates. With the physical periodic side 500.00039189 kpc the total volume was 125000293.91970618 kpc³. The sum of absolute discrepancies between raw density times geometric volume and stored mass divided by total mass was 2.90e−4. Using the masses directly gave 10008775376.269024 Msol summed in double precision. The maximum relative error in the normalized means times volume was 2.22e−16. This last check only verifies normalization.
- A1 had 1,040,131 active slopes. The lower bound formed from each cell mean minus its radius times gradient norm remained positive. A separate tetrahedral integration checked 128 random cells (seed 11381), 16 with large gradient times centroid displacements, 8 densest and 8 near periodic walls. All 160 resolved, 141 had nonzero slopes and the largest relative mass error was 2.50e−11 or smaller.

### Detector sampling

Repeat the previous fixed A1 camera from snapshot 005 on snapshot 010 at widths 104, 208, 416 and 832. Keep a 26 × 16.25 kpc field of view, 18 kpc depth, 12 neighbours and identical rays for all three density models. Ratios below divide the sum of projected columns by the piecewise constant sum in that crop. The last column compares the two maps pixel by pixel using sum of absolute differences divided by the constant sum.

| Pixels | Generator fit | Conservative fit | Conservative relative L1 |
| --- | ---: | ---: | ---: |
| 104 × 65 | 0.922766 | 1.001319 | 2.505% |
| 208 × 130 | 0.924385 | 1.000260 | 2.421% |
| 416 × 260 | 0.922963 | 1.000212 | 2.541% |
| 832 × 520 | 0.922388 | 1.000100 | 2.522% |

A cropped projection includes partial cells and samples pixel centers. Individual pixels can brighten or dim. At 832 × 520 the largest conservative to constant ratio reached 1.252. The total ratio alone cannot establish cell conservation.

### Stellar populations and extinction

Compared integrated luminosities against pynbody calc_mags using initial stellar masses. All 15,848 AGORA metallicities lie above the installed LSST table, all 10,984 A1 values below it. The number of ages outside the table is 198 and 349 respectively. For an in-range reference, 28 cosmobox stellar particles with ages from cosmological age differences matched to a tolerance of 3e−14. The [guide](../../conservative_starlight.md) records the SSP, dust-law source and restrictions.

The example uses a shared stretch within each panel pair. Before spatial filtering, the ratios of direct to intrinsic luminosity for the assumed dust-to-metals ratio 0.30 were as follows.

| Simulation and resolution | i | r | g |
| --- | ---: | ---: | ---: |
| AGORA 512 × 320 | 0.43885 | 0.39526 | 0.33865 |
| A1 416 × 260 | 0.97704 | 0.96994 | 0.95764 |

The zero-dust check reproduced the clear frame. For AGORA at 128 × 80, increasing quadrature from 4 to 16 samples per segment changed the direct RGB image by 1.20e−4 in relative L1. Additional runs used ratios 0.10 and 0.60. The calculation measures direct light only. The gas transfer still reports grey transmittance and geometric coverage.

### Final checks

192 volume and layering checks and 28 documentation and package-guide checks passed. The fast suite passed 4,362 tests with 62 deselected. The full suite passed 4,424 tests in 311.85 seconds. Both suites used two OpenMP threads and one MKL and OpenBLAS thread, with 10 existing warnings about SQLite WAL and empty selections. The standalone gravity executable passed. Ruff, mypy (275 files and the separate typing contract), distribution versions, offline lock and bilingual work index checks passed.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #95](https://github.com/wx-ys/pynbody-extras/pull/95) merged on 2026-12-22 at [`37b2e3e`](https://github.com/wx-ys/pynbody-extras/commit/37b2e3ee39725abf594ce40d34fd5bb2b8247fb4).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
