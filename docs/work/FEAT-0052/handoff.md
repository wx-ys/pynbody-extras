## 2026-12-22 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-22 19:10 +08:00 — Codex @ Windows

- State: review
- Done: added optional native Voronoi traversal, supplied and fitted gradients, foreground attenuation of stellar sources on both volume types and time-tagged scene loaders. The [example](../../../examples/evolve_volume.py) uses the existing camera, transfer functions and movie writer.
- Next: human review of [ADR-041](../../adr/0041-evolving-volume-scenes.md) and the native path on top of [FEAT-0051](../FEAT-0051/en.md). Check other platforms before release.
- Commands: used the Makefile equivalents for distribution versions, offline lock check, Ruff, both mypy runs, fast and full pytest, index and docs checks. Rebuilt the optional extension in the uv environment with inexact sync and ran the standalone gravity tests using MSVC C++17 and OpenMP. Ran both Python snippets from the [guide](../../evolving_volumes.md), compared their Chinese equivalents and decoded the example with FFmpeg.
- Failing test: the initial tests lacked the native index, with_gradients, scene and timeline classes and example. Subsequent regressions exposed empty stellar families, stellar weights in cosmological units and excessive fitted slopes in diffuse cells. The density-jump test gave 12500000.8125 at a local minimum with value 1 before slope limiting.
- Blockers: none locally. The six-snapshot run is local validation. CI data tests use the available pynbody fixtures.
- Files: cpp/measurements/voronoi.cpp and bindings, util/voronoi.py, plot/volume, calculate/bins/volumes.py, the bilingual guides, example and five test modules.
- Env: Windows x64, uv 0.13.9, Python 3.11.15, pynbody 2.8.0, MSVC, Agg, PYTHONUTF8=1. No dependency changes.

### Verification

- 183 focused checks passed. The fast suite passed 4,320 tests with 58 deselected. The full suite passed 4,378 tests. Both runs used two OpenMP threads and one thread each for MKL and OpenBLAS, with 10 existing SQLite WAL and empty-selection warnings. Native gravity tests passed.
- A randomized check against the SciPy tracer matched 49,146 ordered IDs for 6,480 finite and periodic rays. Automated tests cover thin cells, periodic seams, endpoint ambiguity, array ownership, unsupported array layouts and independent geometric references.
- For AGORA the native path matched all 298,528 cell IDs and offsets along 6,144 rays. Largest absolute differences were 5.84e−13 kpc in chord length, 8.82e−14 in linear RGB, 2.22e−16 in coverage and 3.97e−14 in transmittance.
- The AGORA stellar test compares one real source with a separately traced foreground column. A three-panel diagnostic shows gas, attenuated light from stellar particles and the joint image for 119,065 gas sites and 15,848 stars. The example uses stellar mass as a brightness proxy. Its opacity and exposure are illustrative.
- With the default limited density fit on AGORA, compare unabsorbed white emission weighted by density relative to 1e8 Msol/kpc³ to the exact piecewise scalar column divided by the same reference. The relative L1 errors at 1, 4 and 16 midpoint samples were 7.20e−5, 1.35e−6 and 2.70e−7. The view used the gas potential minimum, normal (0.2, −0.4, 1), 18 × 12 pixels over 18 × 12 kpc and depth 36 kpc. These numbers test quadrature for this transfer function.

### Isolated disk sequence

The local A1 run used six consecutive non-comoving AREPO snapshots 005 through 010, each with about 1.14 million gas sites. The stellar count grew from 7,264 to 10,984. Snapshot 000 also produced the expected empty stellar layer. The generic snapshot time was identical across the six inputs. Converting the individual HDF5 code times with the stored length and velocity units gave 53.473054, 61.112062, 68.751069, 84.029085, 91.668093 and 99.307100 Myr. The example rejects cosmological input.

Held the first stellar median, camera, transfer function and stretch fixed. Used 12 neighbours, four samples per chord, batches of 512, 416 × 260 pixels and a 26 × 16.25 × 18 kpc view. All six snapshots had finite RGB and full coverage. The 416 × 314 labeled H.264 video decoded to 121 frames at 20 fps. Frames 0, 20, 40, 80, 100 and 120 are snapshot views. The remaining 115 are labeled linear image dissolves. Inspected all six stills and the 76.39 Myr midpoint between 007 and 008. No particle trajectories were inferred.

On snapshot 010, comparing 104 × 65 rays in the same view against piecewise constant values exposed a dense-neighbour artifact. With clipping only to local extrema, the ratio of summed reconstructed columns to summed constant columns was 2.018 and the largest pixel ratio was 165.28. Limiting fitted slopes and bounding both sides symmetrically reduced those ratios to 0.923 and 1.082. This sensitivity check does not establish mass conservation. Keep the constant-field reference for quantitative work.

### Local performance

Use AGORA with the camera at the gas potential minimum, normal (1, 2, 3), a 36 × 24 × 36 kpc view and 96 × 64 pixels. Use white density-weighted emission and opacity strength 0.45 with density reference 1e7 Msol/kpc³. Time full constant-field gas renders with batches of 4,096 and the same native compositor. Switch only the geometry path, temporarily setting the index's native handle to None for SciPy. Exclude loading and index construction. Warm each once, run SciPy/native/native/SciPy twice and take the median of four calls per path. Keep MKL and OpenBLAS at one thread.

| OpenMP threads | SciPy geometry | Native geometry | Ratio |
| ---: | ---: | ---: | ---: |
| 1 | 698.4 ms | 263.2 ms | 2.65× |
| 4 | 705.3 ms | 103.0 ms | 6.85× |

These measurements apply to this machine and gas-only view. Gradient fitting and stellar attenuation incur additional costs.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #94](https://github.com/wx-ys/pynbody-extras/pull/94) merged on 2026-12-22 at [`d6b6cfd`](https://github.com/wx-ys/pynbody-extras/commit/d6b6cfdd818f1507f7304ef31963f92577c25cd7).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
