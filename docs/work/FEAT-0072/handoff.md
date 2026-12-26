## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — [PR #129](https://github.com/wx-ys/pynbody-extras/pull/129)

- Implemented P0–P3. Use `benchmarks/compare/sph_render.py` for fresh and resident measurements, `workers=1` for serial projection and an explicit cache directory or `prepare_sph` for length reuse. Automatic projection concurrency is limited to four. The zoom example now uses full resolution unless `--approximate` is supplied.
- Red evidence included 22 missing execution and benchmark contracts, a missing preparation module and seven zoom failures. Additional regression cases caught loss of float32 transform precision with float64 weights, implicit-weight promotion, thread-local NumPy error handling, a stale tree period and retained volume scratch. The focused run passed 205 tests.
- Validation on Windows with uv and Python 3.11.15 passed the packaging check, lock check, Ruff, both mypy invocations, docs checks and eight package guide tests. The fast suite passed 5,626 tests with 70 deselected. The full suite passed 5,696 tests. Each suite showed 12 pre-existing SQLite and empty-snapshot warnings. Hosted Linux and macOS checks were not run.
- Compared the original `7b327a9` to `0fb59a2` using a local TNG-style snapshot 099, 12,783,513 dark matter particles, 11,933,766 gas cells, pynbody 2.8.0, NumPy 2.3.5, 32 neighbours, 16 pynbody threads, `OMP_NUM_THREADS=4` and four independent projection workers. Each end-to-end mode used a fresh load, 1000 × 1000 pixels and one timed run without figure export. OS file caches were retained.
- Four maps took 72.71 s originally, 44.56 s with no disk cache, 49.83 s creating the cache and 23.65 s with a hit. Five projections instead of six. Zero smoothing searches on a hit. All four saved arrays were byte-identical across these runs, with matching units, extents, redshift and age. Retained the existing example unit assumptions and the HDF unit inference warning. An independent process verified both cached families and reproduced the original four maps. With resident gas fields, independent, batched serial and batched parallel runs took 31.37 s, 24.84 s and 8.68 s, with five, four and four calls respectively. All pixels matched.
- The six full-resolution maps took 44.32 s and matched the original algorithm with approximation disabled (45.69 s). The explicit approximate mode took 41.34 s and matched the previous default (41.99 s). Halo selection, spin, orientation and masses matched. Relative to full resolution the approximate zoom and halo p99 errors were 20.34% and 16.06% on common finite pixels with a nonzero reference.
- These results compare algorithms on one host and snapshot. They do not establish physical ground truth or cross-platform speedups. A cache hit reuses one search result. Tiny periodic fixtures can vary between independent multithreaded upstream searches. See [ADR-058 draft](https://github.com/wx-ys/pynbody-extras/pull/128) for separate P4 and P5 review.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #129](https://github.com/wx-ys/pynbody-extras/pull/129) merged on 2026-12-23 at [`13157ab`](https://github.com/wx-ys/pynbody-extras/commit/13157ab4c6c7cfb56137be9b25711a7376734f3d).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
