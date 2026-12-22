## 2026-12-22 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-22 20:14 +08:00 — Codex @ Windows

- State: review
- Done: five optional pybind11 bindings, portable bin and image integration checks, a shared post view in both import orders and earlier unit and mask validation. See [ADR-043](../../adr/0043-volume-kernels-and-image-views.md).
- Next: human review of the native and registration boundaries. Verify other platforms before release.
- Commands: rebuilt the core with uv sync --offline --frozen --inexact --all-packages --all-extras --reinstall-package pynbodyext-core. Used Windows equivalents of make check and test-all, standalone gravity tests with MSVC, and the [volume benchmark](../../../benchmarks/compare/volume.py).
- Failing test: initially missing volume_midpoints, gradient_sample, gradient_moments, stellar_light and volume_coefficients. Both import orders failed to provide image.post. Detached axes accepted pc boundaries with kpc coordinates. Projection recipes lost masks for normal, north, resolution and depth, and rejected a scalar pynbody width. Large transfers failed for NumPy scalar strengths and references until converted to Python floats.
- Blockers: none locally. Validation covers Windows only. Existing archives cannot recover discarded input units.
- Files: cpp/measurements, cpp/bindings, calculate/bins, plot/image, plot/volume, util/_image_views.py, properties/grid_rays.py, tests/test_volume_*native.py, tests/test_volume_bin_integration.py, benchmarks and the [guide](../../volume_rendering.md).
- Env: Windows x64, Python 3.11.15, NumPy 2.3.5, pynbody 2.8.0, MSVC C++17 with OpenMP, Agg and PYTHONUTF8=1. The extension remains optional.

### Frame and projection timings

Run `uv run --no-sync python benchmarks/compare/volume.py --threads 4 --repeats 4`.
On AGORA, keep the existing native traversal and compositing for both paths.
Switch only the five new bindings. Each path warms once, then alternates
with the other. The table gives medians over four projections or frames.
Exclude I/O, deposition, index construction, cell geometry and gradient fitting.

| Measurement | New kernels off | New kernels on | Speedup |
| --- | ---: | ---: | ---: |
| Cartesian velocity, 96 × 64 | 60.94 ms | 21.96 ms | 2.78× |
| Voronoi density-weighted velocity, 96 × 60 | 156.70 ms | 82.27 ms | 1.90× |
| Grey gas and stars, 96 × 60 | 457.96 ms | 175.77 ms | 2.61× |
| Conservative density and RGB dust, 96 × 60 | 444.56 ms | 212.15 ms | 2.10× |

All ten arrays had zero maximum absolute difference in this run. A separate
comparison loaded the Python package at merge 37b2e3e from a temporary
git archive and used the same rebuilt extension for the original bindings.
The velocity map and RGB, coverage and transmittance for three frames again
matched exactly. No cross-platform bitwise guarantee follows. The AGORA
stellar example clips 198 ages and 15,848 metallicities to table edges.
This tests numerical consistency only.

### Bin, image and replay checks

Center the physical AGORA snapshot on the minimum gas potential. Select
the 96,900 gas centers strictly inside a 36 × 24 × 36 kpc box. Compare
ordinary mass.sum.density on 96 × 64 bins with the full-depth z integral
of the corresponding 96 × 64 × 48 density field. Set the axes by range and
count. Both maps have 214 missing pixels at the same locations. The relative
L1 difference over populated pixels is 2.45e−16. Pixel area times the sum
recovers 6,579,198,142.276435 Msol within 3.34e−16 relative. The Gini values
are 0.5759152420118628 and 0.5759152420118627. The latter was recovered
through the portable in-memory store and by signature replay.

Direct all-site Voronoi projection in that camera gives Gini
0.577940250307973 before and after portable image encoding. This path
has different spatial sampling. Neither axis alignment nor equality of
particle selection applies generally to raw Voronoi and binned fields.
Explicit edges longer than the 128-byte signature limit require the original
array to rebuild a recipe. The portable image itself retains its edges.

### Final checks

The fast suite passed 4,396 tests with 62 deselected before four more
scalar regression cases were added. After those fixes, 104 focused tests
passed and the final full suite passed 4,462 tests in 244.04 seconds. The
10 existing warnings concern SQLite WAL and an empty selection. Both suites
used two OpenMP threads and one BLAS thread. A separate process with
the native module disabled passed 111 focused tests. The standalone
MSVC gravity executable reported ALL PASS. Distribution metadata, offline
lock, Ruff, both mypy checks, guide tests, index and docs checks passed.
The seven Python snippets match between guide translations. Ran the new
recipe example including signature replay and PSF followed by Gini.

## 2026-12-22 — Merge

The user requested merging [PR #96](https://github.com/wx-ys/pynbody-extras/pull/96).
Verified merge commit `baaba7c43957f2503bb143add16e05a3b36ca699` on main.
The pre-merge Windows evidence is above. FEAT-0055 branches from this commit.
