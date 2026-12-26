## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:


## 2026-12-23 02:40 +08:00 — Codex on Windows

- State: review
- Done: Added explicit query parsing and typed View methods. Scalar path distributions share traces, limiter cuts and percentile ordering. The Python and optional native backends integrate constant atoms and continuous linear pieces. Reviewed high-offset moments, isolated segmented percentile accumulation, rejected ambiguous units and masked selection lengths, and repaired panel and tile display.
- Failing test: Initially 19 missing query and native cases, 17 display regressions, 10 unit and region cases, 11 variance and segmentation cases and 6 native quantile boundary cases. Further tests caught a lost large-offset slope and a near-zero continuous quantile. Preserve these cases when changing the reducer.
- Commands: Ran the repository checks with the project interpreter, including both mypy modes, Ruff, offline uv lock, distribution metadata, guide examples, docs, pytest and MSVC native tests. A sandboxed sdist run could not lock the shared uv cache. Both build tests passed on retry. The final suite uses a local offline uv cache.
- Files: See ADR-053, the paired visualization guides, tests/test_sightline_queries.py and tests/test_ray_percentiles_precision.py.
- Env: Windows, Python 3.11.15, pynbody 2.8, MSVC and OpenMP.
- Next: Review the physical percentile definition, floating-point behavior of the native kernel and the new explicit input checks before merging.
- Blockers: No external data is required for the added CI tests. Linux, macOS and live database services were not exercised.

### Snapshot validation

- On one 401² detector, a separate distance-envelope traversal and independent reconstruction on 20 rays agreed to 2.6e-13 km/s in velocity percentiles. A 17² window agreed to 7.2e-15 km/s when switching only the percentile kernel. Median width P84 minus P16 increased from 33.19 to 34.28 km/s on reconstruction. Discrete percentile jumps can dominate the local change.
- A measured 8,583-leaf tree and an equivalent constant 128³ grid gave identical 128² percentile, width and column maps. The recovered mass matched the input. The prior three X-ray energy maps and seven gradient diagnostics were unchanged.
- A local 32² end-to-end projection of three percentiles, excluding input and field setup, took median 83.0 ms versus 11.7 ms for constant cells and 693.7 ms versus 31.7 ms with reconstructed values, comparing three Python and nine native repetitions. Timings are machine and workload specific. No private data or scripts with local paths are part of this change.


### Final verification

- The final unfiltered pytest run passed 5,100 cases with 10 existing warnings from SQLite WAL and an empty snapshot. The standalone native suite, Ruff, both mypy configurations, bilingual guide examples, work index, package metadata and lock checks passed.
- Review the two commits separately for the audit fixes and for the shared query feature.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #105](https://github.com/wx-ys/pynbody-extras/pull/105) merged on 2026-12-23 at [`7210a8f`](https://github.com/wx-ys/pynbody-extras/commit/7210a8f020deb9021e4098f3bb4f4bceb55cf697).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
