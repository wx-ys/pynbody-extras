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

## 2026-12-29 — Codex

- State: review
- Done: submitted [PR #179](https://github.com/wx-ys/pynbody-extras/pull/179) from main 417a7ec. Added three-start comparison per Gaussian count and a per-ID agreement screen for intervals. Validate saved fixed predictions on their original stars before using them at another epoch. Shared orbital units and plane conventions across modules. Rechecked the native stellar views, calculation graph, receipts and portable histories.
- Next: human review of the stellar selection and potential boundary, physical groups, candidate evidence and ADR-082. Check the PR and extended compatibility results before integration.
- Commands: the equivalents of make check and make test-all passed in the managed environment. The fast selection passed 9,389 with 11 optional skips and 74 deselections. The all-marker run with optional table support passed 9,474 with no skips and four existing warnings about empty input, deprecated access and unit inference. All 86 dedicated tests and 174 provider, import, guide and catalogue checks passed. Verified versions, lock, lint, both type checks, tests/import_graph.py --private-base origin/main, refresh_disclosure.py --check and check_docs.py --base origin/main --check-retention. Ran the bilingual examples, benchmarks/compare/stellar_decomposition.py --particles 20000 --repeats 3 --auto and separate local multi-family, orbit and randomized checks.
- Numerical checks: maximum relative jc error 6.04e-8 and posterior discrepancy below 1.07e-13 on the analytic sample. In the single-thread comparison on 20,000 tracers, cached moments took 46.35 ms versus 187.70 ms for centred EM, with traced peaks of 2.35 and 1.57 MiB respectively. The default automatic search took 5.92 s, median of three warm runs. Allocation tracing omits some native memory. Randomized permutations, cuts and mass budgets passed for 150 comparisons. Local inputs were re-read independently. Checked field resolution, initialization, mass weighting, subsampling, soft and hard totals, formation boundaries and time alignment. Local observations remain outside version control.
- Failing test: a fast run spanning a catalogue change failed the worked-example lookup for the shared orientation basis. Regeneration followed by a fresh process and a full rerun resolved it. The base comparison also found private imports during development. Promoted shared contracts in their owning modules and retained the checks. A stale model with shifted means previously passed shape checks. A new replay regression rejects it.
- Blockers: no remaining local failure. Reference circles in asymmetric fields are approximate. Refining the force model can change membership. Converged initializations can disagree. Eccentric orbits can require adaptive integration and conserved energy alone cannot resolve frequencies.
- Files: paired guides, ADR-082, example, benchmark and tests listed in meta.json. Commit 68dcfd8 contains only the required retirement of eleven expired records and the bilingual history entries.
- Env: Windows, managed Python 3.11.15 with the native build, four computation threads and one linear algebra thread for the regression suites. The analytic benchmark uses one thread.
