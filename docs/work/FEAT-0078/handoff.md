## 2026-12-25 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-25 — Four-stage implementation for [#137](https://github.com/wx-ys/pynbody-extras/issues/137)

- Implemented the particle display, scaling, finite SPH observation and time/remote workflows in order on the existing viz layer. Reused the detector geometry, kernel quadrature, observation reductions, interactive navigation and optional WebGPU boundary. Splotch at `8d4822d` was a read-only reference. No imports or compiled code from that project.
- The first tests failed on missing `viz.particles`, missing support-aware camera and RGB projection paths, unsupported block factories and collective options, absence of `Scene.sph`, and missing motion, rig, frame writer and remote APIs. The tests now include analytic truncated kernels, sightline comparisons, mixed-unit inputs, cross-rank configuration errors, subprocess interaction and interrupted writes.
- Regression tests reproduced scaled RGB errors, inconsistent rank calibration, worker exception disclosure, family changes at exact sample times, rounding near half a period and loss of stereo separation. A float32 coordinate of 12,345,678 pc was off by 0.00071094 kpc after conversion. The shared utility now promotes the input before scaling. Wide oblique views also retain near and far contributions within the detector's roundoff envelope.
- Ran the 20 Python blocks in the four pairs of guides, 63 prompt examples across six modules and `Scene.sph`, and the synthetic four-panel script at 288 pixels per side. The remote example used a separate Python interpreter over pipes. Two live in-process participants exercised the MPI collective interface. Multi-node MPI and SSH hosts remain untested.
- On the local Splotch `snap_092` example, used the 275,724 gas rows, h = HSML/2, raw simulation coordinates and masses, TEMP with fixed log limits 10⁴ to 10⁸, and a 480 × 360 orthographic image with a one-pixel minimum radius. Eight chunks differed from the unchunked linear NumPy image by 2.43 × 10⁻¹⁶ in relative L1. NumPy and WebGPU multiresolution differed by about 1.50 × 10⁻⁴. The Intel Iris Xe used Vulkan. These differences characterize this input and scale only.
- Checked finite SPH columns and mass-weighted temperatures against an independent scalar SciPy adaptive integral of the cubic spline in dimensionless distance. Scanned all gas rows per ray. Used (−3600, 3000, 3000), normal (0.5, 0.25, 1), 5 × 3 pixels, depth 3800, orthographic width (2400, 1800), perspective field (90°, 65°), panoramic and fisheye views with radial near distance 100. For 60 rays with 54,910 contributing pairs, maximum relative errors were 1.95 × 10⁻¹³ or less for the column and 5.72 × 10⁻¹⁴ or less for temperature. This numerical comparison assumes consistent raw scales and does not establish the snapshot's physical calibration.

## 2026-12-25 — [PR #138](https://github.com/wx-ys/pynbody-extras/pull/138)

- Submitted `e6152ad` for review. Added 88 tests. Fixed two nonconforming API summaries and refreshed the catalogue after the final executable example change. The packaged API inventory now covers 3,251 records and the reader has 4,654 nodes.
- Windows with the uv-managed Python 3.11 environment and two OpenMP threads. Ran the Makefile equivalents via `uv run --no-sync python`. Distribution versions, `uv lock --check`, Ruff, both mypy modes, documentation and disclosure checks passed. The focused run passed 129 tests.
- The initial sdist-to-wheel test exposed a setuptools path expansion error in a sandbox temporary folder containing braces. Re-ran the full suite in the normal Windows environment. The fast suite passed 7,049 tests with 71 deselected and the complete suite passed 7,120 tests. Each reported 13 warnings. No exclusions were added.
- Additional check with two independent local Python processes using a pipe-based communicator on the sample gas. At 160 × 120 with multiresolution enabled, alternating rows differed by 5.65 × 10⁻¹⁶ in relative L1. An empty second partition reproduced the image exactly. The worker's filtered RGB8 image stayed within half a quantization step of the local result.
- Await review. Cluster MPI, an actual SSH connection and non-Windows hosts have not been verified locally.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #138](https://github.com/wx-ys/pynbody-extras/pull/138) merged on 2026-12-25 at [`aeb507e`](https://github.com/wx-ys/pynbody-extras/commit/aeb507ed8f3898d967c949c68078796fc90443c0).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
