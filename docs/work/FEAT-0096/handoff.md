## 2026-12-30 — Codex

- State: in-progress
- Done: read PR #181, FEAT-0092, ADR-084, the guides, benchmarks and owning code. Defined science and performance gates.
- Next: verify the original control experiment. Compare masked covariance, search calibration and intervals to independent references.
- Commands: `scripts/locate.py PhotometricDecomposition`, `scripts/locate.py pynbodyext.imaging.photometry.experiments.recover`, locked sync and baseline benchmark.
- Failing test: the base lacks calibrate and covariance in the fit interface.
- Blockers: none for implementation. Scientific and architectural decisions require review.
- Files: FEAT-0096, numerical imaging and the existing photometry adapters.
- Env: managed Python 3.11 on an independent worktree from dcd09fde.
