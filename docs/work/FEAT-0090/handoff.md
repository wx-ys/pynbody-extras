## 2026-12-29 — Codex

- State: in-progress
- Done: reserved FEAT-0090 on an independent worktree at 417a7ec. Checked active work and the field, frame, measurement and timeline contracts. Reviewed the primary papers.
- Next: implement and validate the features, estimators, component selections and histories.
- Commands: uv sync --locked --all-packages --all-extras and scripts/locate.py PotentialModel.
- Failing test: scripts/locate.py StellarDecomposition reports no source on main.
- Blockers: none for development.
- Files: paired FEAT-0090 specifications.
- Env: Windows, managed Python 3.11.15.

## 2026-12-29 — Codex

- State: in-progress
- Done: implemented energy-matched features, six estimators, custom membership, component filters and history budgets. Added ADR-082, paired guides, a runnable example and a numerical benchmark. Isolated the random stream per Gaussian count. Restored creation-time precision at birth boundaries and checked the complete mass view before resolving a field calculator.
- Next: finish the all-marker and fast suites, repeat numerical checks with the final sampling convention and submit the independent branch for review.
- Commands: 77 focused tests passed. 168 disclosure, provider, postprocessor, import and guide checks passed after regeneration. The example, guide code and analytic benchmark ran. The first fast pass reported two failures, 9370 passes, 11 optional skips and 74 deselections.
- Failing test: the installed catalogue lagged a guide edit. Refreshing it fixed the catalogue comparison. The local shallow-clone fixture failed to start its shell in the sandbox and passed unchanged with normal process access.
- Blockers: none for development. Human review remains necessary before integration.
- Files: analysis/stellar.py, analysis/histories/components.py, stellar extension providers and numerical kernels, filters/filt.py, tests/test_stellar_*.py, examples/stellar_decomposition.py and benchmarks/compare/stellar_decomposition.py.
- Env: Windows, managed Python 3.11.15. The data checks use the existing local snapshot reader and an isolated cache. No simulation files are tracked.
