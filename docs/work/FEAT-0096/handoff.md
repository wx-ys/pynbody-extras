## 2026-12-30 — Codex

- State: in-progress
- Done: read PR #181, FEAT-0092, ADR-084, the guides, benchmarks and owning code. Defined science and performance gates.
- Next: verify the original control experiment. Compare masked covariance, search calibration and intervals to independent references.
- Commands: `scripts/locate.py PhotometricDecomposition`, `scripts/locate.py pynbodyext.imaging.photometry.experiments.recover`, locked sync and baseline benchmark.
- Failing test: the base lacks calibrate and covariance in the fit interface.
- Blockers: none for implementation. Scientific and architectural decisions require review.
- Files: FEAT-0096, numerical imaging and the existing photometry adapters.
- Env: managed Python 3.11 on an independent worktree from dcd09fde.

## 2026-12-30 — Codex

- State: review
- Done: extended the existing fit, recovery and Study paths with held-out calibration, complete host and component searches, failure bounds, refit intervals, fixed covariance and the optional projected Jacobian. Published synthetic checks and paired guides. Reproduced #181's 119 completed pure-disk comparisons out of 128. Verified pinned default and variance results in both directions with dcd09fde.
- Next: review ADR-091, the unidentifiable-parameter and failure policy, periodic mask limits, distinct solver optima and separate scientific and timing evidence. Integrate upstream #182 at f35bdbae, regenerate the catalogue and index, then rerun checks before submitting the PR.
- Commands: locked sync, Makefile equivalents with `uv run --no-sync python`, import graph checks, example and guide replay, and both acceptance series in `benchmarks/photometric_validation.md`. 284 focused tests on Python 3.11. Python 3.14 with no native extension passed 283 focused tests and skipped nine native cases. The fast suite passed 9,708, skipped 11 optional pandas tests and deselected 74 data or slow tests. The full suite with pandas and data passed 9,793 with four warnings.
- Failing test: initial runs found stale disclosure data and the restricted runner blocked a temporary Git clone. Refreshed generated files and reran with the clone available. Earlier revisions failed raw centred covariance, control separation, multi-host, v1 payload and high-contrast whitening checks. Retained regression tests and explicit numerical limits. The first type check on grouped references flagged an unreachable conversion. Corrected the accepted type and reran both type checks. All reproduced issues above passed after correction. Numerical and scientific limitations are recorded in the validation report.
- Blockers: none for opening the PR. Architectural and scientific review remains pending.
- Files: FEAT-0096, ADR-091, imaging photometry, PSF operator, existing calculator adapters, generated catalogue, tests, guides, example and benchmarks.
- Env: independent worktree from dcd09fde on Windows. Locked Python 3.11.15 with native extensions, pandas 3.1.2 for data tests, and a separate Python 3.14.10 environment for portable checks. Built both Windows wheels from a clean archive of 5922be4f and ran isolated core and full probes. Numerical thread pools were limited to one thread.

## 2026-12-30 — Codex

- State: review
- Done: integrated main at f35bdbae in 4be784f4. Preserved both decisions in the design index, regenerated the shared catalogue and work index and checked the feature diff against main. Opened [PR #185](https://github.com/wx-ys/pynbody-extras/pull/185) and recorded the promoted guides, examples, benchmarks and tests.
- Next: check the PR jobs on the latest commit. Review the scientific assumptions in ADR-091 and the optional solver separately before merging.
- Commands: Makefile equivalents with `uv run --no-sync python`, including distribution versions, Ruff, both type checks, documentation, disclosure and tests. Also ran `uv lock --check`, import graph checks against main, retention, the runnable example and paired snippets. The combined photometry and orbit tests passed 354. Fast tests passed 9,777 with 11 optional skips and 75 deselected. The complete suite with data and pandas passed 9,863 with four warnings. Added a paired two-band check to the noise benchmark. On 64 searches the largest gain difference between masked FFT and Cholesky was 3.72 × 10⁻¹¹ on both Python versions. All observed and held-out decisions agreed. The Python 3.14 environment passed 283 focused tests with nine native skips and all 324 covariance stress checks.
- Failing test: none outstanding. The full suite reported an empty snapshot, a deprecated angular momentum helper and two warnings that HDF5 units could not be inferred. The import cycles match the base and the eager graph is acyclic.
- Blockers: human review pending. Keep the item in review until integration.
- Files: FEAT-0096 and the promoted paths in its metadata.
- Env: Windows, locked CPython 3.11.15 with native code and pandas 3.1.2 for the full suite. Also tested CPython 3.14.10 without the compiled extension. Built both source archives and wheels from a clean export of 4be784f4. The artifact pair check and isolated native probes passed in both core and full environments.

## 2026-12-30 — Codex

- State: review
- Done: the initial PR head passed all five checks. Main then advanced to 0622c5f7. Integrated #183 by regenerating both API audits, the work index and the installed catalogue. No photometry implementation or test changed during this integration.
- Next: verify the complete suite and the checks on the updated PR. Record the final counts in #185. Review ADR-091 and the solver evidence before merging.
- Commands: rebuilt the locked core extension for the upstream orbit change. Ran the Makefile equivalents for the lock, versions, Ruff, both mypy checks, documentation and disclosure. The import cycles match 0622c5f7. The combined photometry, orbit and potential selection passed 384 tests. The figure example and paired guide snippets passed.
- Failing test: none. The first build was interrupted and the locked rebuild completed.
- Blockers: human review pending.
- Files: generated inventories and FEAT-0096. The diff against main contains no native change.
- Env: Windows, CPython 3.11.15 with the rebuilt native extension.
