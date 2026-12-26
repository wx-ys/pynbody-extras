## 2026-12-22 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-22 — Implementation and validation

- State: review. The architecture decision [ADR-050](../../adr/0050-shared-mesh-grids.md) needs human review.
- Done: reused the DTFE locator on measured volumes, bound detached field snapshots and added joint samples, detector slices and Cartesian grids for DTFE and Sibson. The scalar Post retains its existing signature. Multi-field VolumePlan, SQLite, HDF5, region reads and replay are tested together.
- Files: [mesh bindings](../../../pynbodyext/plot/volume/interpolation.py), [periodic stars](../../../pynbodyext/plot/volume/_dtfe.py), [block traversal](../../../pynbodyext/plot/volume/_mesh_grid.py), [native reductions](../../../cpp/measurements/interpolation.cpp), [writer](../../../pynbodyext/viz/grid_io.py), [Post](../../../pynbodyext/calculate/bins/volumes.py) and [snapshot benchmark](../../../benchmarks/compare/viz_snapshot_mesh.py).
- Failing tests: the scene built three DTFE meshes for two fields and a slice. The first shared mesh run had seven failures, native multi-column tests had eight failures and eight setup errors, and the multi-field recipe had six failures. The writer and joint slice functions were missing. Two unit tests later caught pc coordinates treated as kpc. Three deposition regressions exposed internal-edge drift and small masses lost in a coarse voxel. A dense open star at a relative scale of 1e-6 failed to close with whole-period anchors.
- Next: review the native interfaces, runtime cache lifetime and global two-pass normalization. Rebuild a measured mesh when positions, site order or the box change. Rebinding arrays assumes unchanged generator order.
- Env: Windows, project uv environment, MSVC and pybind11. Use `uv sync --frozen --offline --inexact --all-packages --all-extras --reinstall-package pynbodyext-core` to rebuild from a populated cache.
- Blockers: none for review. Other operating systems and live PostgreSQL were not exercised locally.

### Scientific and resource checks

The first pass sums support for each generator over the full volume. The second pass can read temporary sparse rows or recompute them. Each mass channel uses a separate amplitude. Compensated sums also handle sites missed by all voxel centers. A regression deposits one mass of 1e16 and 30,000 unit masses in a single voxel. The old sum lost every unit mass. A shifted boundary at 0.3 now places a missed site on the right even when the grid starts at −0.4.

The writer produced two float64 fields from 100 periodic sites in separate Windows processes using 32³ blocks, batches of 4,096 and temporary weights. Going from 128³ to 160³ changed the output from 33,573,520 to 65,574,904 bytes. Peak working sets were 136.66 and 136.65 MiB. An interrupted 8192³ request tested bounded first-block allocation and cleanup only. No complete 8192³ product was built. The source mesh, physical columns, per-site arrays and axis vectors still occupy memory. Sparse temporary files can exceed the final HDF5 size.

### Split zoom snapshot 198

Read 11 shards in place. The header and per-shard counts agreed and 2,961,545 gas generators had no exact duplicates after periodic folding or physical conversion. The physical box side was 51,668.149907 kpc and the gas mass was 7.635352421653778e14 Msol. Use the [benchmark commands](../../../benchmarks/README.md#check-a-split-arepo-gas-snapshot) with a local snapshot directory. The data are external to the repository.

The seeded 24,576-site subset changes the tessellation. In one Windows run under load, 2,048 queries of x velocity, specific internal energy and density took 34.11 ms separately and 12.13 ms jointly with DTFE. Sibson took 2,755.41 ms separately and 833.97 ms jointly. These times exclude construction. Periodic shifts changed values by at most 6.8e-14 of each channel's peak. The 18³ disk mass relative errors were −1.11e-16 and zero. These single-run times measure shared geometric work and do not predict general speedups.

The first full DTFE trial was stopped before a 793,800-point fallback allocation. Scaling refined blocks locally resolved that case. A subsequent run identified 66 unmatched boundary tetrahedra involving 67 sites in three of 256 cores. Closing an open star with nearby generators before using distant images resolved the mismatches. No coordinate jitter, duplicate removal or relaxation of the four-corner check was used.

## 2026-12-23 — Full snapshot and final checks

The final subset replay took 6.57 ms jointly and 19.61 ms separately for DTFE, 621.67 ms jointly and 1,638.84 ms separately for Sibson. Both disk integrals and the shift errors agreed with the previous subset run.

The full run used all gas sites. Prepare a periodic mesh with six DTFE workers or one natural-neighbor index. Select `fields=("vx", "u")` and `masses={"rho": "mass"}`. Sample 1,024 uniform positions from seed 197, compare each channel to the separate scalar sampler, then shift by (2, −1, 3) box lengths. The target edges are `(linspace(0, 1, n + 1) - 0.17) * L` for n = 24, 20, 17. Write through HDF5Storage with 8 × 7 × 6 blocks, batches of 247 and cached weights. Check the periodic flag and the volume integral after reopening. A 3 × 2 × 3 crop of specific energy matched the full file and was finite in extent.

| Reconstruction | Maximum absolute shift error / channel peak | Integrated mass / input − 1 | Process peak | Elapsed |
| --- | ---: | ---: | ---: | ---: |
| DTFE | 5.55e-14 | −1.11e-16 | 2,541.0 MiB | 220.1 s |
| Natural neighbor | 5.72e-14 | −7.77e-16 | 1,066.7 MiB | 55.8 s |

Both site volume sums matched the box volume to floating-point precision. DTFE had a test-only stop before a Qhull allocation exceeding 300,000 sites. The stop was never triggered in the final run. Timings include loading, binding, sampling and disk checks with other tests running. These coarse grids exercise unsupported sites, periodic invariance and integrated mass. They do not establish spatial convergence for the galaxy.

A separate 256³ test used 100 uniform periodic sites, lognormal masses and a normal scalar from seed 6101. With two OpenMP threads, 32³ blocks and batches of 4,096, the 268,516,632-byte HDF5 volume took 15.80 s with temporary weights and 24.79 s when recomputing them. Process peaks were 137.56 and 138.64 MiB, respectively. Chunk-wise integration reproduced the input mass to displayed precision in both runs. A small field crop matched direct point sampling. Scratch file size depends on the number of nonzero neighbors.

### Verification

- `uv run --no-sync python -m pytest -q --tb=short` passed 4,924 tests in 431.18 s. The fast run with `-m "not data and not slow"` passed 4,854 with 70 deselected. The ten existing warnings concern SQLite WAL and an empty particle selection.
- With the optional extension disabled, 118 interpolation, geometry, grid and recipe checks passed with 38 native and data cases deselected. The eight package guide tests passed. The Python examples in the mesh section of the guide ran successfully.
- Distribution metadata, `uv lock --offline --check`, Ruff, both Makefile mypy invocations, standalone MSVC gravity tests, `scripts/render_index.py`, `scripts/check_docs.py` and `git diff --cached --check` passed.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #103](https://github.com/wx-ys/pynbody-extras/pull/103) merged on 2026-12-23 at [`890e34d`](https://github.com/wx-ys/pynbody-extras/commit/890e34df0b66e92c06d2a017dea5c00a371a94b4).
- Verification: Checked the merge against the paired acceptance record and the evidence above.

## 2026-12-26 · Historical links

- Files: [`pynbodyext/plot/volume/_dtfe.py`](https://github.com/wx-ys/pynbody-extras/blob/890e34df0b66e92c06d2a017dea5c00a371a94b4/pynbodyext/plot/volume/_dtfe.py), [`pynbodyext/plot/volume/_mesh_grid.py`](https://github.com/wx-ys/pynbody-extras/blob/890e34df0b66e92c06d2a017dea5c00a371a94b4/pynbodyext/plot/volume/_mesh_grid.py), [`pynbodyext/plot/volume/interpolation.py`](https://github.com/wx-ys/pynbody-extras/blob/890e34df0b66e92c06d2a017dea5c00a371a94b4/pynbodyext/plot/volume/interpolation.py)
