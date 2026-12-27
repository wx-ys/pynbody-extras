## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 — Codex / Windows

- State: in-progress
- Started at `26bbb9c` for issue #159. Timed the two sweeps, apertures and final measurements separately.
- Initial failure: all 23 initial cases in `tests/test_isophote_parallel.py` rejected the new threads keyword. Added a concurrent-calls case covering balanced sweeps and a single ring.
- Added per-call scheduling with optional OpenMP, retained angular factors, deferred scatter and exact boundary checks on regular scanlines.
- Next: verify both builds against serial measurements, run repository checks and record reproducible timing evidence.
- Env: uv, CPython 3.11, MSVC C++17, OpenMP enabled and disabled.

## 2026-12-27 — Codex / Windows

- State: review
- Done: kept converged neighbours in order and paired independent samples for unbalanced sweeps. Limited automatic teams by workload and scratch space. Added the scaling benchmark and bilingual guidance.
- Verification: 168 focused tests passed with OpenMP. A separate, complete serial build passed 137 isophote tests. Metadata, lock, Ruff, both mypy runs, scientific docstrings, documentation and catalogue checks passed.
- Benchmark: `uv run --no-sync python benchmarks/compare/isophote_scaling.py --size 1024 --radii 64 --repeats 9`. Automatic execution took 59.10 ms for free geometry and 19.83 ms for fixed geometry. The corresponding single-thread medians were 145.64 ms and 120.00 ms.
- Next: finish local and hosted regression checks, then review ADR-071 and the optional default omission in Post recipes.
- Blockers: none.

## 2026-12-27 — Codex / Windows

- State: review in [PR #160](https://github.com/wx-ys/pynbody-extras/pull/160), implementation at `7adb476`.
- Verification note: keep pytest temporary files outside the checkout. A nested metrics probe inherits the project root when the compiler's temporary directory is reused. The five observer tests passed with the normal system temporary directory. Both suite runs restarted with the corrected environment and unchanged tests.
- Next: see the PR for final check results. Await maintainer review before merging.

## 2026-12-28 — integration check

- State: done
- Done: Confirmed #160 in the first-parent history at `c6c8645`.
- Next: Maintain docs/isophotes.md and its regression coverage.
