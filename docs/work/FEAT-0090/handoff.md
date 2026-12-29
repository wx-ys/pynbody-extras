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

## 2026-12-29 — Codex

- State: review
- Done: addressed a wide-integer promotion failure in 73227fb and added radial phase-coherence checks in 2dc42e9. The detached and live measurements share annular harmonics and disk-plane coordinates. The two grids test local coherence with minimum particle and effective mass support. Opposite phases at different radii can cancel globally. The new warnings leave labels and probabilities unchanged on the remeasured samples.
- Next: review ADR-082, the alignment convention and the evidence requirements in [PR #179](https://github.com/wx-ys/pynbody-extras/pull/179). Check both the PR and extended compatibility jobs on the review commit.
- Commands: the four stellar test modules passed 91 cases. The broader run passed 627 cases including those modules, 17 precision tests and checks for transforms, shared bins, filters, database and documentation. The fast run passed 9,399 with 11 optional skips and 74 deselections. The all-marker run with optional table support passed 9,484 in 663.78 s with no skips and four existing warnings. Repeated the version, lock, lint, typing, private import, reference catalogue and documentation checks. The local entry points are in the paired guides.
- Numerical checks: benchmarks/compare/stellar_decomposition.py --particles 20000 --repeats 3 --auto gave maximum relative jc error 6.04e-8 and posterior difference below 1.07e-13. The feature calculation took 35.21 ms. Cached moments and centred EM took 42.10 and 180.57 ms, with traced peaks of 2.35 and 1.57 MiB respectively. The default full search took 5.23 s. Rechecked 150 randomized pairs, all six estimators on local multi-family samples, direct annulus sums and portable replay in separate processes. Opposite cold disks defeated reflection. Misaligning the plane of a circular disk alone produced an apparent second harmonic. Independent ID intersections recovered both endpoint budgets. No local data or individual measurements are in the branch.
- Failing test: [P2 on macOS](https://github.com/wx-ys/pynbody-extras/actions/runs/52466280290/job/162306956904) exposed a saturated conversion of the largest unsigned integer in tests/test_per_bin_precision.py. Two signed minima also failed locally through floating point overflow. Kept the original tests and added five cases. A binary precision oracle agreed on 69,786 conversions. An initial local radial cross-check accumulated independent property rotations. Discarded that run and used a reversible pipeline with coordinate restoration and independent harmonic checks.
- Blockers: no outstanding local test failure. A coherent second harmonic can also come from tides or spiral arms. An inferred edge depends on aperture and resolution. Human review is pending.
- Files: the paired guides and tests in meta.json, the common basis in util/camera.py, annular harmonics in kernels/bars.py and integer promotion in calculate/bins/columns.py.
- Env: Windows, managed Python 3.11.15 and native build. Regression runs used four computation threads and one linear algebra thread. Benchmark timings are single-thread medians of three warm runs.
