## 2026-12-30 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-30 — Codex / development and validation

- State: in progress on an independent worktree started at 34a3f2fb.
- Done: reproduced the missing symbols, compared analytic, quadrature, local separation and integrated estimates, added shared branch inversion and three-reference stellar histories. Proposed ADR-090. Reviewed the spherical and oblate canonical transformations, turning limits, ID and formation clocks, and measured support. Checked both guides by running their ten paired code blocks.
- Next: integrate the latest main, regenerate shared outputs, repeat checks and submit for review.
- Commands: ran the focused orbit, stellar and workflow suites, the runnable example, and the comparison benchmark with and without local measurements. Replayed two measured systems, an eight-interval stellar history, independently binned masses and covariance sums, a centre interpolation holdout and a matched-time frozen-field control. Inputs and particle results stay local.
- Failing test: the first broad run overlapped development. It recorded five failures among 9,516 executed tests. The new zero-point and adiabatic convergence tests exposed real errors and passed after correction. The packaged catalogue and measurement links need regeneration after integration. The retention fixture could not clone a temporary local repository inside the sandbox and passed separately with ordinary local process access.
- Blockers: no implementation blocker. Numerical convergence does not bound action errors in a general field. Human scientific review remains open.
- Files: see the paired actions and migration guides, ADR-090 and their linked examples, tests and benchmark.
- Env: managed Python 3.11, noninteractive figures, built native modules.
