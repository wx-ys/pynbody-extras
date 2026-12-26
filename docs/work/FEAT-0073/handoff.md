## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — [PR #131](https://github.com/wx-ys/pynbody-extras/pull/131)

- Implemented P4 in `dd00a95`, P5 in `58e1e40` and tree isolation in `d5035ec`. The PR is based on the approved decision in [PR #128](https://github.com/wx-ys/pynbody-extras/pull/128). Integrate that design first and retarget this PR to main.
- Red evidence included missing `ScatterIndex` and `scatter_sums` bindings, missing dispatch and benchmark functions, a suppressed NumPy overflow warning and five failing tree-reuse cases. Supplying distinct snapshot lengths before explicitly computing tree lengths changed all 160 later density results on one fixture. The new code preserves source provenance and restores the existing tree reference.
- Built the C++17 extension with MSVC and OpenMP using the uv environment. Passed 239 focused checks, then 56 centre, tree, benchmark and documentation tests after dispatch calibration. Distribution metadata, lock, Ruff, both mypy modes, docs checks and the original `sph_fields.py` comparisons passed. Windows fast tests passed 5,707 cases with 70 deselected. All 5,777 tests passed in the complete suite. Each run reported 12 existing warnings from SQLite WAL and an empty snapshot.
- Local TNG-style snapshot 099 on Windows, 11,933,766 gas cells, Python 3.11.15, pynbody 2.8.0, NumPy 2.3.5, 32 neighbours. Reused verified lengths and compared count, mass density and a mass-weighted temperature sum at 1000 × 1000. Four-thread query times were 421.91 s for the old scan, 83.63 s for indexed pairs and 25.91 s for fused accumulation. The single-thread fused run took 38.30 s. All variants matched every pixel and edge bit, field order, names and physical units. Peak process working sets were 2884, 2460, 2913 and 2913 MiB respectively. One run per configuration. Some measurements overlapped native compilation or testing. Treat timings as indicative.
- Both pair paths emitted 1,311,605,679 candidates. Indexed visits fell from 12,010,469,000 to 64,294,939. P5 emits no pair records on eligible slabs. A separate 256 × 256 gas density, temperature mean and magnetic field mean batch took 73.96 s and 26.98 s on the full and indexed pair paths. All three maps and both axes were bit-identical. The HDF unit inference warning and existing magnetic conversion remain.
- Synthetic comparisons exercised small, sparse, dense and wide kernels. The six-slab wide case showed no reliable index gain. Start at eight slabs, 4096 images and below 50% occupancy. Bound native index and fused slab workspace separately. Retain pairs for unsupported statistics, overflow and extreme weights.
- First access to gas smoothing took 13.20 s with one tree and one search. The next family view shared storage and tree. Reload and verification took 0.91 s from the local cache. An explicit sample search on the same tree took 12.03 s and preserved the field. All lengths matched. Do not infer provenance from a field name, override the global derived array or reuse a parent's lengths as a selected-sample search.
- Run `benchmarks/compare/sph_centre.py` with `--variant scan --save …`, then `--variant index` and `--variant auto` with `--compare …`. Keep the source population, resolution, units and thread settings fixed. Linux and macOS have not been tested. Normalized fusion remains subject to separate review.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #131](https://github.com/wx-ys/pynbody-extras/pull/131) merged on 2026-12-23 at [`08388d3`](https://github.com/wx-ys/pynbody-extras/commit/08388d3243530c260cce7c7d729a0d0844fe1c02).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
