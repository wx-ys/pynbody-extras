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
