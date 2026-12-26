## 2026-12-22 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-22 18:26 +08:00 — Codex @ Windows

- State: review
- Done: optional native traversal and compositing, direct nearest-site volume projections, CameraPath and an AGORA movie example. Kept old-extension and pure Python fallbacks. The two volume kinds share transfer, coverage, frame layout and camera trajectories.
- Next: human review of [ADR-040](../../adr/0040-voronoi-and-animation.md) and native validation, after reviewing the base [FEAT-0050](../FEAT-0050/en.md).
- Commands: used the Makefile equivalents in the uv environment. Reinstalled the core extension with uv, checked distribution versions and the offline lock, Ruff, both mypy checks, the generated index, docs and pytest. Built and ran the standalone gravity tests with MSVC C++17 and OpenMP. Ran the two new guide snippets and the documented FFmpeg command.
- Failing test: initially missing VoronoiVolume, camera path module, movie example and native methods. A far-axis pivot regression reproduced precision loss. Direct comoving box lengths also failed unit conversion before passing the generator conversion context.
- Blockers: none locally. Test results below are from Windows only.
- Files: cpp/measurements, cpp/bindings, util/voronoi.py, plot/volume, [guide](../../volume_rendering.md), [example](../../../examples/animate_volume.py) and volume and Voronoi tests.
- Env: Windows x64, Python 3.11.15, pynbody 2.8.0, uv 0.13.9, MSVC, Agg, PYTHONUTF8=1. An exact uv sync pruned the existing pandas 3.1.2. Restored the same version in the workspace environment. No dependency or lock changes.

### Verification

- 188 focused checks passed. Fast suite 4,266 passed and 55 deselected. Full suite 4,321 passed with 10 existing SQLite WAL and empty-selection warnings. Both suites used two OpenMP threads and one thread for OpenBLAS and MKL.
- The Voronoi tests compare random small scenes against independent half-space clipping. Real reference columns come from a separate all-site lower envelope of affine squared distances along each ray. Both direct cell identities and lengths reverse. The independently measured AGORA central and oblique density columns are 445606555.0915061 and 432620193.0585391 Msol/kpc² (64 and 89 segments).
- The cosmological x ray covers 80 segments across one box even though its endpoints have the same generator ID. The seam ray covers four. Their columns are 1722352.814776095 and 8984.849186898135 Msol/kpc². Explicit comoving and physical box sizes agree.
- At 57 degrees and 240 × 160 pixels, an additional comparison used identical 36 × 24 × 36 kpc views. The Cartesian center-selected CIC and all-site Voronoi pixel sums correspond to 6.99968e9 and 6.97212e9 Msol. Selection boundaries and center sampling differ. These sums are not a mass conservation test of the mesh.
- The 320 × 180 H.264 movie decodes to 144 frames at 24 fps. Inspected eight views across the loop. This is a visualization of one snapshot with fixed display parameters. A frame uses scalar density, without time interpolation or line emission calibration.

### Local performance

Use the default scene from render_volume.build_scene with 240 × 160 × 48 cells. Keep OpenMP, OpenBLAS and MKL at one thread. Warm each path once. Measure two rounds in Python/native/native/Python order, taking the median of four calls excluding the load and deposit. Force Python by replacing transfer._volume_kernel with a callable returning None for the benchmark. Restore it afterwards.

| AGORA view | Python | Native | Ratio |
| --- | ---: | ---: | ---: |
| Normal (1, 2, 3), 36 × 24 kpc view, depth 36 kpc, 96 × 64 pixels, white density-weighted emission | 788.9 ms | 230.6 ms | 3.42× |
| Aligned example with velocity_transfer(0.45) | 659.9 ms | 439.1 ms | 1.50× |

Both use density reference 1e7 Msol/kpc³ and opacity strength 0.45. The maximum coverage difference was 4.44e−16. RGB and transmittance matched exactly on these runs. These timings measure the Cartesian renderer. The Voronoi k-d tree and recursive bisector queries remain in SciPy and NumPy. Neither timing establishes a speedup on other hardware.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #93](https://github.com/wx-ys/pynbody-extras/pull/93) merged on 2026-12-22 at [`325b64a`](https://github.com/wx-ys/pynbody-extras/commit/325b64a6c4c45a5ef648a142063e60b9bc548df3).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
