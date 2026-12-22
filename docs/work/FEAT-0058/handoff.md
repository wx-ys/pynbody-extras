## 2026-12-22 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-22 — Windows, CPython 3.11, project uv environment, MSVC

- Continued from [#99](https://github.com/wx-ys/pynbody-extras/pull/99) merged at `15b00fe`. See [ADR-047](../../adr/0047-tracking-and-detector-products.md) for the camera, detector and measurement boundaries. Human review pending.
- Red tests initially failed on missing keyframe, tracking, lens, diagnostic and tile entry points. During implementation, focused tests also reproduced a unitless integer tick rounding onto a snapshot, an invalid fisheye placeholder leaving finite bounds, a full-detector star mask during tiling, a changed HDF5 data type accepted on resume and overflow averaging two 1e308 samples. All have regression coverage.
- Keyframes and VolumeSequence share a physical scheduler. Keyframes use vectorized SciPy rotations and preserve keyed poses. Tracking accepts main-branch keys, pinned Study receipts or particle IDs. Missing targets split the shot. Times are explicit, with no simulated state inferred between snapshots. A tracked particle need not remain near the center. A periodic unwrap assumes less than half a box of motion per axis. The volume and center must share their coordinate frame.
- The [SQLite demonstration](../../../examples/viz_tracking.py) compares a branch lookup, measured centers and shuffled particle IDs across three synthetic Tipsy snapshots to within 1e-4 kpc, then replays the saved CIC density and VolumePost outputs. A separate [movie](../../../examples/viz_tracking_movie.py) uses 121 analytic volumes and two cameras. A live Study may decode stored results during collection. Timed playback loads requested source versions on demand.
- The tiled writer retains the full source and projects stars globally. Use a single writer, immutable inputs and an intact file. Resume hashes all source buffers. A pinned completed file is readable by HDF5Storage. On the AGORA snapshot at 96 × 60, paused after three of sixteen tiles, resumed at batch size 189, then reopened via a verified reference. Maximum absolute differences from the full view were zero for column density, finite coverage, linear RGB, transmittance and render coverage. The scene included fitted gradients and stars.
- Pinhole and orthographic settings keep their historical encodings. A radial solid angle uses detector order. Each illuminated fisheye edge pixel has one interior ray and a clipped aperture weight. A 512 × 512 Camera.rays call took 19.45 vs 47.95 ms for panorama and 22.09 vs 57.54 ms for fisheye, native vs NumPy. These are seven alternating medians after warm-up with two OpenMP threads and single-threaded BLAS. They measure ray generation alone.
- The [AGORA example](../../../examples/viz_mesh.py) compares direct values, limited reconstruction and IDW in a single plane, marking a central ray through 30 cells. The [reconstruction experiment](../../../benchmarks/compare/viz_reconstruction.py) compares eight-neighbor IDW, tetrahedral linear interpolation of supplied scalar densities and Sibson weights from changes of Voronoi volumes. It tests constants, an affine field and periodic translation. Maximum affine errors were 0.43, 1.33e-15 and 8.47e-12 respectively. Relative mass differences at 6³ sample centers were +3.006%, −0.366% and −0.820%. They include quadrature error. No general conservation claim follows. The experiment does not infer DTFE densities from particle masses. The last two methods are reference probes only.
- Local comparison used ArepoVTK src/camera.cpp and src/arepoInterp.cpp. The public IDW diagnostic uses k nearest generators, which can differ from a face-neighbor stencil. Scientific projections still use the original cell integrals.

### Checks

Built the local extension with `uv sync --frozen --offline --inexact --all-packages --all-extras --reinstall-package pynbodyext-core`. Checked the lockfile, distribution versions, Ruff, both mypy runs, work index and bilingual documentation. Standalone MSVC gravity tests passed. The initial fast suite passed 4,673 tests with 66 deselected. After ten additional boundary cases the complete run passed 4,749 tests in 270.03 seconds. Ten existing warnings cover SQLite WAL and an empty particle selection. The focused detector, camera, tracking, diagnostic and layout run including package guides passed 132 tests. With the extension disabled 104 focused tests passed. Linux and macOS and real continuous multi-epoch TNG data remain unverified.

## 2026-12-22 — Merge

Merged [#100](https://github.com/wx-ys/pynbody-extras/pull/100) as `1120f53458872f788f25280618b0a53225a52a86`. The interpolation follow-up is [FEAT-0059](../FEAT-0059/en.md).
