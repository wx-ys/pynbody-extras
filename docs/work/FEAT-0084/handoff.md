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
