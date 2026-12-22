## 2026-12-22 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-22 — Implementation and verification

- Continued from [#98](https://github.com/wx-ys/pynbody-extras/pull/98) at `7ffb1a1`. [ADR-046](../../adr/0046-shared-rays-and-camera-time.md) is proposed for human review. Existing View keys, CameraPath and EvolutionFrame storage formats remain unchanged.
- Red evidence included seven calls for 35 rays instead of one for the same 35 rays, missing native reducer and time scheduler APIs, missing observation support for timed measurements, and a timedelta passing integer batch validation.
- The plot layer gathers a batch of ordered segments once. The C++17/OpenMP reducer accumulates ordinary scalar integrals, positive-weight means and valid fractions together. Exceptional sums are replayed against the same segments. Reconstructed Voronoi moments use the existing limited affine integrator. The transfer and foreground stellar operations consume the shared traversal in their original order. The C++ and NumPy paths retain their separate numerical checks.
- CameraTimeline resolves physical sample times without opening volumes. Moving cameras render each contributing snapshot at the requested pose. Display blends preserve time, source indices and weight. `viz.observe_timeline` measures only actual snapshot matches and shares ray work across maps and the optional render. Use explicit irregular sampling to include every desired epoch.
- Rebuilt the extension with MSVC and uv on Windows. Standalone gravity tests reported ALL PASS. Offline lock, distribution metadata, Ruff and both mypy checks passed. With the extension disabled, 67 focused non-data tests passed. The randomized reducer comparison covered 400 batches with missing values, negative weights and varying scales.
- Ran [the synthetic disk example](../../../examples/viz_timeline.py) with three supplied fields in time and five camera poses. The three measurements matched their corresponding RGB renderings. Checked a 32 × 20 AGORA scene with Voronoi gradients and stars under three camera poses against direct rendering. This used one real scene at two test epochs. A continuous sequence of independent real snapshots remains untested.

### Measured work

Run `uv run --no-sync python benchmarks/compare/viz_observations.py --threads 4 --repeats 5`.
The AGORA benchmark uses a 96 × 60 inclined camera, a 36 kpc box on a 96³ CIC grid or all gas generators, density integral, mean density, density-weighted line-of-sight velocity, velocity coverage and RGB. Each mode traced 28,800 rays independently and 5,760 in the shared observation. The native reducer processed 5,760 rays in each shared run.

| Source | Separate median | Shared median | Ratio | Traced peaks, separate / shared |
| --- | ---: | ---: | ---: | ---: |
| CIC | 240.092 ms | 89.903 ms | 2.67× | 24.43 / 24.40 MiB |
| Voronoi | 389.963 ms | 94.110 ms | 4.14× | 13.33 / 13.32 MiB |

The benchmark excludes source construction. Tracemalloc excludes untracked native allocations. All maps passed rtol and atol of 1e-12. The largest absolute Voronoi difference was 1.192e-7 on a column of about 2.709e8 Msol/kpc². RGB, transmittance and render coverage matched exactly. These are workload-specific results. Linux and macOS remain untested.

### Final checks

Windows equivalents of `make check` and `make test-all` passed. The fast run had 4,574 passes and 66 deselections. The complete suite had 4,640 passes in 267.40 seconds. The ten existing warnings concern SQLite WAL and an empty particle selection. Eight package guide checks and the bilingual index validation passed. The guide's code produced three physical observations and five display frames. Ready for human review.

## 2026-12-22 — Merge

Merged [#99](https://github.com/wx-ys/pynbody-extras/pull/99) as `15b00fe17c8a7818b22a7611ccb25c7787349448`. Follow-up work on shared camera sampling and tracking is recorded in [FEAT-0058](../FEAT-0058/en.md).
