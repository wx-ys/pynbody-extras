## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 — Codex, implementation and calibration

- Started from issue #165 and recorded the native search decision in ADR-074
  for human review. The numerical routines share particle and probe logic.
  The public nodes use the existing calculator graph and detached study records.
- Red tests initially failed to import the public interfaces. After the array
  implementation, six native tests failed because the new tree was absent.
  Further cases exposed spurious variance for a repeated nonzero value, an
  out-of-range neighbour after distance overflow and a rounded tail exceeding
  the total mass. A local outlying tracer motivated two missing-field tests
  for the maximum volume fraction. All of these cases now pass.
- Checked the analytic Gaussian excess mass, a thin sheared population,
  counter-streams, several local scales, explicit particle sums and a velocity
  dilation. Replayed a branch with missing rows after closing the database.
  Compared the native search with fully transformed and exhaustive queries.
- Measured an initial 30 kpc selection, followed all initial IDs at a second
  epoch and compared the intersection, newly formed stars and fixed weights.
  A separate stellar orbit selection used a half-step check. All observations
  and plots stay outside version control.
- Ran the five phase-space test modules on Python 3.11 and 3.14 (53 tests
  each). Native gravity checks also passed. Rebuilt the offline catalogue
  after guide and example edits. Verified the catalogue, package guides and
  feature modules together (73 tests).
- Reproduce from the repository root with `uv run --no-sync python -m pytest
  -q tests/test_phase_space*.py` in a shell that expands globs, then run
  `uv run --no-sync python examples/phase_space.py`. Use the full environment
  for the saved study test.
- Next, finish package checks and the full suite, then request human review.

## 2026-12-27 — Codex, verification and review

- Opened PR #167 for issue #165 and moved the issue to human review.
  Commit `c06dd26` contains the implementation and proposed ADR-074.
- Ran the Windows equivalents of `make check` from the worktree root.
  Distribution metadata, the lock, lint, both typing commands, documentation
  and catalogue checks passed. Fast tests passed 8,270 cases, skipped 11
  optional table cases and deselected 71 data or slow cases.
- Ran the equivalent of `make test-all` with the optional table library.
  All 8,352 cases passed, including the data, slow and optional table tests.
  The 13 warnings concern existing database, empty-selection and unit checks.
  Verified both distribution artifacts and isolated core and full installs,
  including the installed native search, density and distribution calculators.
- Replayed 4,096 real stellar tracers on a two-node study with shuffled rows.
  The original references survived a saved-table reload after closing the
  database. Refitting the same 229 IDs reproduced both direct curves.
  Verified additive contributions in a common stellar field and tracked
  all 24,302 initial members of a satellite through a catalogue change.
- Checked 71 pairs of local curves across 242 thresholds. Only aggregate
  findings appear in the specification. Raw inputs, figures, the local
  replay archive and individual particle IDs remain outside version control.
- Next, review ADR-074, the choice of smoothing controls and the exact
  native search boundary. The change awaits human review before merge.

## 2026-12-27 — Codex, reversible control

- Added a free-drift check to both guides after a volume-preserving
  deformation shifted the high-density tail of a fixed stellar cohort.
  The drift response depends on threshold, metric and neighbour rank.
  This is a sensitivity test, without a correction to the observed D.
- Executed the paired snippets on the same 8,192 stars. The examples
  agreed. The catalogue check detected the changed guide as expected.
  Regenerated the offline catalogue and verified it, the bilingual docs
  and 73 focused tests. No numerical code changed in this follow-up.
- PR #167 remains open for review of ADR-074.

## 2026-12-27 — Codex, completion

- The maintainer requested integration of PR #167. Completed the paired
  outcomes, metadata and index for issue #165. Retain the item in
  `docs/work/` through the retention period.
- All five automatic PR jobs passed at `3d389f0`. The implementation
  passed 8,352 tests locally with all optional table and snapshot cases.
  The revised guides and installed catalogue passed the 73 focused
  checks and both isolated installation probes.
- Replayed 140 unequal-mass and threshold controls and 24 comparisons
  between native and independent array searches. The largest relative
  density difference in these comparisons was below 2 × 10⁻¹³.
