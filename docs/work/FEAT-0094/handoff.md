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

## 2026-12-30 — Codex / numerical review

- State: implementation under review on the integrated base dcd09fde.
- Done: checked the cold radial time integral and both phase branches, the box and loop limits of a separable oblate field, the centred cylinder, the independent whole-turn sampling test and separate held-out frequency coverage. Reproduced a missing inner solution and a spurious unique solution where a fitted force reverses. Resolved these in the shared ring sampler while retaining requested knots and keeping measured gaps. Added a direct check of the circular equations to the benchmark.
- Next: rerun the focused and repository checks and the end-to-end comparison from original snapshots, then open the PR and record the final results.
- Commands: ran the paired guide examples, the short orbit and curve benchmark, two disjoint frozen controls, orbit phase and fit comparisons, multi-epoch mass and radius budgets, and the optional table tests. All 101 optional table checks passed. The supplied grids, empirical speeds, changing centres and cohort choices were varied separately.
- Failing test: before correction the new zero-spin, sampling, zero-drift and force-edge regressions failed. Staged checks passed for 70 action and workflow cases and 52 guiding, stellar and migration cases. After integrating main, the fast suite had 9,698 passes, 11 skips, 74 deselections and one failure. A repository link check treated two adjacent factors of the same equation in the paired guides as a file link. The corrected expression separates those factors.
- Blockers: none for the implementation. Human scientific review of ADR-090 is pending.
- Files: paired action, migration and stellar guides, benchmark, guiding and action analyses, their kernels and regression suites.
- Env: managed Python 3.11 on Windows. Raw inputs, intermediate arrays and figures remain local.
