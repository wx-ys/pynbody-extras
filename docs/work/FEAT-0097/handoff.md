## 2026-12-30 — Codex

- State: in-progress
- Done: created a separate branch from dcd09fde and reviewed PR #164, ADR-073, the field, gravity, orbit and stellar consumers, tests and timing code.
- Next: reproduce the missing adaptive behavior and establish numerical and timing controls.
- Commands: uv sync --locked --all-packages --all-extras and python scripts/locate.py PotentialExpansion.
- Failing test: locate.py AdaptivePotential found no source.
- Blockers: none
- Files: both specifications and meta.json
- Env: managed Python 3.11 on Windows.

## 2026-12-30 — Codex

- State: in-progress
- Done: implemented opt-in spherical, grid and disjoint composite search, influence and Poisson covariance, conservative derivatives, held-out reports, archive replay and workflow propagation. Added analytic controls and benchmarking drivers. Tried two private simulations, including a fixed-chart two-output comparison.
- Next: complete the paired guides, rerun benchmarks after the streaming change, verify the full suite and publish for human review.
- Commands: uv run --no-sync python -m pytest on the adaptive, expansion statistics, field and orbit fidelity tests (57 passed), ruff on changed files, both numerical experiments, mypy on package and bin typing (599 files), import_graph.py --private-base origin/main, build_disclosure.py --audit-docs (401 tools).
- Failing test: the initial adaptive calls and frequency stability method were missing. Independent controls exposed overlapping test points, an unweighted preset radius, incomplete reference audits, lost phases, angular aliasing and infeasible diagonal scheduling. The original cases now pass. Direct sums and weak azimuthal terms can still disagree with a fitted model. Preserve failed physical budgets.
- Blockers: none
- Files: analysis/adaptive.py, analysis/potential_quality.py, the source and search helpers, potential and orbit providers, kernels, products, benchmarks and tests.
- Env: managed Python 3.11, one BLAS thread. Numerical fixtures are synthetic. Raw simulations and local reports stay outside the repository.
