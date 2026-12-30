## 2026-12-30 — Codex

- State: draft
- Done: documented the requirements and the decision to share orbit measurements, units, fields and detector conventions.
- Next: validate the numerical design against independent synthetic targets.
- Commands: `scripts/locate.py` for the existing potential, integration, frequency and projected kinematics interfaces.
- Failing test: none
- Blockers: none
- Files: FEAT-0095 and ADR-085 in both languages.
- Env: managed Python 3.11 on Windows.

## 2026-12-30 — Codex

- State: in-progress
- Done: built and measured the batched library, sparse contributions, constrained solver, replay, comparisons and figure adapters. Added tilted rings and a stationary rotating triaxial distribution with analytic targets. Documented the choices in ADR-085 and the scientific and cost guides.
- Next: integrate the updated main branch, regenerate the shared inventories, rerun the repository checks and report the code inventory and scientific limits in the PR.
- Commands: used the managed environment for `tests/test_schwarzschild_*.py`, `examples/schwarzschild.py --convergence` with a fresh output directory, the rotating example test and `benchmarks/compare/schwarzschild.py` up to 100,000 columns. The latest documentation contract, science and comparison selection passed 61 cases.
- Failing test: before correction, an extreme light-to-mass coefficient let a feasible vertex dominate the SLSQP stopping scale. A cold aperture could also show spurious finite V/sigma. Both regressions now pass. The initial fast run exposed a nested temporary-directory conflict, an out-of-date catalogue and missing See Also sections. Focused reruns passed using the system temporary directory and refreshed metadata.
- Blockers: no implementation blocker. Human review of the science and API decision remains open.
- Files: `analysis/schwarzschild`, orbit kernels, product blocks, the postprocessor, visualization helpers, examples, guides, benchmark and corresponding tests.
- Env: Windows x64, CPython 3.11.15, headless plotting. Retain only synthetic inputs and results in the public record.

## 2026-12-30 — Codex

- State: review
- Done: submitted [PR #182](https://github.com/wx-ys/pynbody-extras/pull/182) on an independent branch from dcd09fde. Updated the category inventory and installed catalogue. Verified the sampling, projection, fitting, replay, persistence, graph and display paths. Added an independent first-order check after the iterative optimizers and measured the cost of the rotating potential, PSF and frequency evidence. The diff adds 4,378 package lines and removes 70, excluding generated files and including docstrings. A local trace of the 70 new tests reached 1,325 distinct Python lines in 41 unchanged package files below the new modules. That count excludes native code and unexecuted paths.
- Next: review ADR-085, the rotating velocity convention, objective and constraints, storage and public entry points. Confirm the PR checks before merging. Close the work record after merge and verification.
- Commands: ran the Makefile equivalents for check and test-all, both documentation checks including retention against origin/main, the catalogue audit, 19 module doctests, all 10 guide snippets, both examples and the benchmark commands in the cost guide. The full local run with optional pandas passed 9,753 tests with four existing warnings. Focused tests passed 70 cases with compiled extensions. On the Python 3.14 portable path, 68 passed and two native-only cases skipped.
- Failing test: six regression cases reproduced premature termination when a high-precision measurement hid a weaker row. A separate enumeration exposed an overly strict check on a zero weight. After correction all 2,048 small comparison fits passed. The first rotating benchmark failed the coverage check at the original leapfrog step. Both guides retain the poor drift outcomes with commands to reproduce them. The earlier quick-suite failures are resolved.
- Blockers: human review remains open. A feasible fixed-field fit alone cannot establish uniqueness, gravitational self-consistency or live stability.
- Files: the paired Schwarzschild guides and ADR-085, orbit analysis, kernels, product blocks, postprocessor, existing figure adapters, benchmark, examples and eight test files.
- Env: Windows x64, CPython 3.11.15 with native kernels, headless plotting, CPython 3.14 portable checks. CPU load varied during timing. Use a fresh output directory for each example.

## 2026-12-30 — Codex

- State: review
- Done: switched the analysis layer to the shared public orbit units. The former private path re-exported the same constants and converters. Frame conventions and numerical results are unchanged.
- Next: verify the refreshed PR checks and review ADR-085 before merging.
- Commands: reproduced the P1 import check with `uv run --no-sync python tests/import_graph.py --private-base dcd09fde0cb9e42852acbbd5f68b38b95e3eb714`. The same check, Ruff, formatting and all 148 orbit and superposition tests passed after the change.
- Failing test: P1 flagged a new cross-package private import of `KPC_PER_MYR` at 8641739a. The local Makefile checks alone did not exercise that diff.
- Blockers: scientific and API review remains open. The automated reviewer skipped this diff due to its size.
- Files: `pynbodyext/analysis/orbits.py` and this handoff.
- Env: Windows x64, managed CPython 3.11.15, native kernels, headless plotting.
