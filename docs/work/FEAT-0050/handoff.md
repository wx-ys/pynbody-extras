## 2026-12-22 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-22 18:04 +08:00 — Codex @ Windows

- State: review
- Done: implemented Field3D.volume and replay via Post, detached multi-field VolumeData, shared Camera and grid statistics, projection images, immutable visual transfer functions and ordered CPU rendering. Added an AGORA example and bilingual guide.
- Next: human review of [ADR-039](../../adr/0039-cartesian-volume-rendering.md), especially the calculate/plot boundary, observer direction, detached units and coverage semantics.
- Commands: used the Makefile equivalents in the uv environment. Checked distribution metadata, the offline uv lock, Ruff, both mypy invocations, fast and full pytest, package guides and the generated documentation index. Ran all four Python examples in both guides after checking the code blocks were identical.
- Failing test: initial volume tests reproduced the axes/edges rejection in ProjectionImage, missing OffAxisProjection.image and missing volume imports. The AGORA integration test first failed on the missing example module. The original native cancellation replay test caught an early refactoring regression. Kept the original callback path and rechecked that test.
- Blockers: no outstanding local failures. The first full run could not lock the uv cache for two packaging tests. A subsequent run loaded an earlier test before the example gained explicit plot labels. Both were rechecked in a clean full run.
- Files: [volume guide](../../volume_rendering.md), [AREPO example](../../../examples/render_volume.py), calculate/bins, plot/volume, properties, util, tests/test_field_volume.py and tests/test_volume_*.py.
- Env: Windows x64, Python 3.11.15, uv 0.13.9, pynbody 2.8.0, native grid extension, PYTHONUTF8=1 and Agg. Linux and macOS have not been exercised here.

### Checks and scientific limits

- Fast suite during development: 4,208 passed, 51 deselected. Focused projection, measurement, rendering, data and package tests: 154 passed. Final full run: 4,280 passed with 10 warnings in 202.70 s (OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1). The existing warnings concern SQLite WAL and an empty selection.
- With the default 57 degree view of agora_100.hdf5, the selected mass is 6.99968447e9 Msol and the fractional residual in the integrated surface density is −7.327e−15. At 83 degrees it is −6.994e−15. These are axis-aligned projections of the rotated CIC grid. They do not establish resolution convergence or fidelity to the original Voronoi mesh.
- In the 83 degree view with the same velocity colors, reversing the rays and matching the image columns changes clear linear RGB by at most 9.95e−14. With visual optical depth 0.45 at 10 Msol/pc², the maximum channel change is 1.064 and transmittance agrees. These are arbitrary display intensities.
- For an extra oblique AGORA check, use the 60 × 40 × 24 example grid, observer (−6, −9.2, −40) kpc, normal (0.15, 0.23, 1), full angles (64, 46) degrees, near 10 kpc, depth 60 kpc and 48 × 32 pixels. White density-weighted transparent emission with reference 1e7 Msol/kpc³ agrees with the normalized scalar integral to 1.78e−15 absolute. All 109 missed rays have zero RGB and NaN integral. The maximum coverage discrepancy is 3.34e−16.
- The periodic CIC cosmobox_015.hdf5 test independently checks total gas mass, transparent rendering and full coverage. The visual coefficients do not calibrate line or dust emission. Use the physical ray_transfer solver for unit-bearing transport.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #92](https://github.com/wx-ys/pynbody-extras/pull/92) merged on 2026-12-22 at [`2e8d2aa`](https://github.com/wx-ys/pynbody-extras/commit/2e8d2aa755cdab141e353e6b5fd288d0f10872ec).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
