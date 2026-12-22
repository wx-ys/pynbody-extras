## 2026-12-22 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-22 — Windows implementation for review

- Built `pynbodyext.viz` on the existing typed fields, Bin3D deposition, VolumePlan, ImagePlan, registered Post operations, Measurement and ValueCodec. [ADR-045](../../adr/0045-visualization-and-field-storage.md) is proposed for review. No new dependency or SQL schema change.
- Added C++ `viz_array` for unit conversion and masking of strided native float32/64 images and grids. Unsupported layouts use NumPy. Unscaled unmasked arrays keep their dtype through a direct copy. Callers must not mutate borrowed memory concurrently. Existing C++ field, projection and rendering kernels remain in use.
- Added portable settings and linear results. A joint stellar layer changes the render only. The database summarizes new visual products, including named Pipeline outputs, and preserves existing cache and receipt ownership. A lookup filters confirmed summaries. It does not backfill old records or create a per-field SQL index.
- The first tests failed to import viz. Later tests caught missing nested externalization, failure to select a Pipeline leaf, missing stellar and time-frame handling, and overflow of masked integer fills. All targeted regressions now pass.
- Used the uv-managed Windows Python 3.11.15 environment with NumPy 2.3.5 and pynbody 2.8.0. Rebuilt the native extension with MSVC. The standalone gravity tests reported ALL PASS. Offline lock, distribution versions, Ruff and both mypy checks passed. With the native module disabled, 52 non-data visualization tests passed.
- Ran `uv run --no-sync python examples/viz_observation.py --output agora-observation` on the real AGORA AREPO snapshot. The 288 × 144 edge-on view includes gas column, density-weighted y velocity and illustrative velocity RGB. After a 450 pc PSF the respective column and red Gini values were 0.5906 and 0.5601. Replayed Calculator branches agree with the reopened products. In a fresh process with particle loading forbidden, reconstructing the saved signature reproduced the plan hash, camera and both statistics. Tested all three code blocks in the [guide](../../../pynbodyext/viz/README.md) with a file-backed input.

### Array timing

Run `uv run --no-sync python benchmarks/compare/viz_arrays.py --threads 4 --repeats 11`.
Two warmups precede alternating timed calls of VolumeData.from_arrays with a Boolean mask and pc to kpc conversion. Each pair produced equal arrays, including the NaN locations.

| Input | NumPy median | C++ median | Ratio |
| --- | ---: | ---: | ---: |
| Contiguous 128³ | 11.113 ms | 4.756 ms | 2.34× |
| Reversed and strided 128 × 192 × 128 | 15.943 ms | 5.444 ms | 2.93× |

These synthetic timings exclude rendering, file I/O and database queries. Multiple scientific maps still use independent projections. A time-dependent camera scheduler and shared ray traversal are outside this work. This run did not cover Linux or macOS.

### Storage considerations

By default, values remain inline. With HDF5Storage the threshold defaults to 64 MiB per eligible output. Keep the original absolute directory and all version files with the database backup. The write can leave unreferenced files on failure. Full SHA-256 verification incurs a scan even for region reads unless disabled for trusted immutable files. Cartesian grids use the field product format and its reserved field names. Arbitrary arrays support region reads. Other visual products currently load as whole values.

### Final verification

The Windows equivalents of `make check` and `make test-all` passed. The fast suite had 4,532 passes and 66 deselections. The complete suite had 4,598 passes in 258.46 s. Both runs reported ten existing warnings about SQLite 3.50.4 WAL operation and an empty particle selection. Eight guide tests passed and the bilingual index is current. The new PR is for review. No remote compatibility matrix was run.

## 2026-12-22 — Merge

[PR #98](https://github.com/wx-ys/pynbody-extras/pull/98) merged into main at
`7ffb1a18c458a61233a45aea2669a426b9e3c3a1`. FEAT-0057 continues the shared
traversal and timeline work.
