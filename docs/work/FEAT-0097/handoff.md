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

## 2026-12-30 — Codex

- State: review
- Done: implemented and tested paired coefficient statistics, deterministic fit and evaluation budgets, solver calibration, held-out quality, disjoint composite models and static field diagnostics. Verified version 1 loading, version 2 replay, signatures, Pipeline, pinned Study, downstream coverage and fixed-basis comparisons. Extended only the supported explicit angular range of the native recurrence. Added paired guidance, ADR-089, four benchmark drivers and an executable example.
- Next: human review of ADR-089, especially the calculator and archive contract, accuracy gates and native harmonic range. Keep this item in review until merge and verification.
- Commands: uv sync --frozen --all-packages --all-extras --reinstall-package pynbodyext-core, both adaptive example modes, adaptive_accuracy, adaptive_dynamics, adaptive_angular and adaptive_scaling (five repetitions at 10,000, 100,000 and 1,000,000 sources). Cross-read fixed v1 archives between dcd09fde and this checkout and independently audited selection and validation from 11 v2 archives. Compared trajectories and circularity to a frozen particle reference and tested sensitivity to three directions of grid refinement locally. The platform lacks Make. Used its packaging, lint, mypy, fast and full pytest, docs index and disclosure equivalents with uv run --no-sync. Fast pytest passed 9,681 tests with 11 optional pandas skips and 75 deselections. Full pytest with snapshot fixtures and pandas 3.1.2 passed 9,767 tests with no skips. Four warnings concern an empty selection, a deprecated unit helper and HDF unit inference.
- Failing test: original reproduction and intermediate controls above. A localized companion exceeded the old angular ceiling. Tight budgets could discard all useful combinations in the five-source control. The regression tests now recover both signals. A Git shallow-clone fixture failed inside the sandbox. Interrupted early suites and two completed intermediate suites also exposed catalogue issues. Both completed suites failed test_every_measurement_index_name_leads_to_an_example_and_a_contract before adding the six See Also sections. The reruns include the fixes and new controls. Adding the frozen-field checks to the validation guide required regenerating the installed catalogue. Its nine tests and consistency audit passed. Some scientific budgets still fail and are recorded as such.
- Blockers: no technical blockers. Human review pending.
- Files: docs/adaptive_potential.md, docs/adaptive_validation.md and their Chinese pairs, docs/adr/0089-adaptive-expansion.md and its pair, examples/adaptive_potential.py, benchmarks/compare/adaptive_*.py, the field, downstream, product and provider modules, cpp/measurements/orbit_fields.cpp and focused tests.
- Env: managed Python 3.11.15 on Windows with native gravity and local snapshot fixtures. One BLAS thread. Private source data and numerical results remain outside version control.

## 2026-12-30 — Codex

- State: review
- Done: submitted PR #183 against main at dcd09fde. Replayed the stored direct integration comparison and the separate circularity and curvature checks.
- Next: check the final PR revision and request human review through the open PR. Close the record only after merge and verification.
- Commands: git diff origin/main --check, python scripts/archive_work_item.py --expired, python scripts/check_docs.py --base origin/main --check-retention.
- Failing test: none in the final local runs. Earlier failures are recorded above.
- Blockers: human review pending.
- Files: paired specifications, metadata and handoff for FEAT-0097.
- Env: same managed environment as above.
