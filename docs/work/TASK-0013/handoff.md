## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 04:16 +08:00 — Codex on Windows

- State: review
- Done: Audited the Python package at `0177fd8`. Kept the existing layering, numerical algorithms and stored formats. See [decisions and review queue](en.md) and [中文说明](zh-CN.md) for retained compatibility and the four separate follow-ups.
- Failing test: Six cases in `test_weighted_query_batches.py` and `test_ray_statistics_precision.py` failed for negative infinity. A cold derived lookup ran the condition three times. Five new typing assertions saw only BinsArray. Optional symbol lookup was missing. Four store and database cases parsed one stored signature two or three times. Independent review reproduced lost extension parsing, custom scope, recursive get/load and bypassed record conversion. Added regressions for all four. An early fast run also caught the stale work index.
- Commands: Used the Makefile equivalents with `uv run --no-sync python`. Regenerated the index. Distribution synchronization, `uv lock --check`, Ruff on package and changed tests, mypy with and without the project plugin, package guides, work documentation and `git diff --check` passed. Fast pytest passed 5,161 tests with 70 deselected. The original negative typing probes still check for unsupported attributes in both mypy modes.
- Files: Live queries and ValueRecorder calls, result persistence, optional lookup and finite-weight checks, regression tests, typing fixtures and paired READMEs. No native source, build or dependency changes.
- Env: Windows, uv 0.13.9, Python 3.11.15, pynbody 2.8.0, NumPy 2.3.5, SQLite 3.50.4. Used existing CP311 extension and local test data. No Linux, macOS or live PostgreSQL run.
- Next: Human review of query routing and per-read signature reuse. Keep the follow-ups independent.
- Blockers: None for review.

### Compatibility checks

- Scanned 308 Python modules. No startup cycles and five deferred cyclic groups before and after. The package source decreased by 136 lines. An AST scan for matching functions after dropping names and docstrings found no remaining exact duplicates spanning four or more body lines. This cannot establish semantic equivalence or detect all dynamic callers.
- Loaded the changed Python modules from the base commit in one fresh interpreter and from the working tree in another. The 313 existing callable signatures inspected across those modules retained parameter names, kinds and defaults. All 13 explicit export lists matched. Return annotations were deliberately narrowed for scalar fields.
- Built a synthetic snapshot of 192 gas and 128 star particles with NumPy seed 177. Compared x, xy and xyz grids with 5, 4 and 3 cells on the respective axes over [−1, 1]. Used full, stellar, gas and alternating-row selections. Single and grouped calls, explicit weights, portable round trips and SPH gave 368 matching comparisons of type, units, name, shape, dtype and numerical bytes. Nine bare, eager and single-column recipe signatures matched exactly. The negative-infinity regressions are separate. This comparison covers finite synthetic data only.
- Ran both language versions of the three-star example directly from their Markdown blocks, plus the selection, explicit weight, description, one-off callback and reusable recipe examples.

## 2026-12-23 04:19 +08:00 — Codex on Windows

- State: review
- Done: The unfiltered suite passed 5,231 tests in 305 seconds, including data-backed checks and source distributions. Nine SQLite WAL warnings and one empty-selection warning remained. No skips. Rechecked the 28 documentation tests and 14 extension tests. Both mypy modes passed after making the negative probes explicit.
- Commands: `uv run --no-sync python -m pytest -q --tb=short -rs --durations=8` with Agg, two OpenMP threads and one BLAS thread.
- Files: `8f93667` covers storage, `2194fd5` optional kernels and `f6240ce` query handling and typing.
- Next: Review against base `0177fd8` before merging.
- Blockers: None for review.

## 2026-12-23 — Codex on Windows

- State: done
- Done: Merged #109 at `c1e2ccc`. The merge tree matches the verified head `051cdb3`.
- Next: Resolve the four separate findings in [TASK-0014](../TASK-0014/en.md).
