## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 05:10 +08:00 — Codex @ Windows

- State: review in [PR #158](https://github.com/wx-ys/pynbody-extras/pull/158) for issue #157 and proposed ADR-072.
- Done: shared detector, mask and harmonic primitives, independent velocity geometry search, conditional pixel and bin uncertainties, typed profiles, image plans, replay, portable values, native projection and stable compact sort keys. Added bilingual guides and the analytic comparison script.
- Next: review the velocity objective, selection of well-constrained rings and the projection fallback criteria. See the PR for final local suite and hosted checks.
- Commands: used the Windows equivalents of `make check` and `make test-all`, rebuilt with and without OpenMP, exercised both guides, ran `benchmarks/compare/kinemetry.py --repeats 7` and repeated with an optional local MAGPI reference.
- Failing test: 39 initial failures for missing public and native entry points. Subsequent cases exposed mask-dependent geometry, unstable velocity origins, mutable Post settings and rounding at coverage and axis ratio limits. All 57 new cases passed. An independent serial build passed 204 related tests.
- Verification: the paired specifications contain timing and accuracy results. The initial full run overlapped unfinished guide and catalogue updates and reported five failures there. Regenerated the catalogue, completed the links and reran checks. The fast suite passed before the last edge cases and the full rerun was started. Final counts belong in the PR.
- Blockers: human review required before merging. Calibration of correlated PSF noise and geometry uncertainty is outside the fixed-geometry errors.
- Files: `cpp/image`, `cpp/measurements`, the calculation, property, imaging and kernel layers, tests, benchmark, docs and the generated catalogue. No external reference implementation, simulation or survey files in Git.
- Env: Windows x64, uv 0.13.9, CPython 3.11.15, MSVC 14.44, NumPy 2.3.5, pynbody 2.8.0.

## 2026-12-27 05:18 +08:00 — Codex @ Windows

- State: review in PR #158.
- A combined reversal, twist and localized fifth harmonic exposed competing geometric minima. At three radii on a disc with q = 0.75 the first solver returned 1.00, 0.47 and 0.40. A separate least-squares fit found smaller residuals close to the input q.
- On complete rings, compare refinements from different starting ratios and stop retrying for a small residual relative to the measured velocity contrast. Added two regression fields and the reproducible `--stress` benchmark. Across 2,916 rings the maximum absolute q error was 0.033. All 206 related tests passed in a fresh serial build.
- The previous full run passed 8,126 tests with 11 missing-pandas skips. Rerunning with the CI pandas overlay on the final implementation. See the PR for the final counts. Review ADR-072 before merging.

## 2026-12-27 09:08 +08:00 — Codex @ Windows

- Integrated main at `c6c8645` into PR #158. The old branch rejected `fit_isophotes(threads=4)` and Git reported six conflicts.
- Combined the shared detector and weighted solver with the isophote factorization reuse and thread limit. Regenerated the work index and disclosure catalogue from both APIs.
- Verified 248 focused tests with OpenMP and 196 tests against a separately loaded serial extension. Replayed 216 simulated and 64 observed velocity rings and six photometric profiles against saved results. All profile columns matched byte for byte.
- Commands included `python setup.py build_ext --inplace --force`, a second build with `PYNBODYEXT_OPENMP=0`, `python scripts/refresh_disclosure.py` and the focused pytest suites. See PR #158 for the full regression and hosted checks.
