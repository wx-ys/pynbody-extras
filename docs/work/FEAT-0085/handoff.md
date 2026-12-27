## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 16:19 +08:00 — Codex @ Windows

- State: in-progress
- Done: started from main at 8eea79f using the supplied specification. Reserved FEAT-0085 and ADR-075 after checking adjacent worktrees. Compared the target and self force paths and reviewed the literature.
- Next: reproduce the missing interfaces with tests. Extend existing gravity traversal and use detached measurement records for time analysis.
- Commands: uv sync --locked --all-packages --all-extras
- Files: docs/work/FEAT-0085
- Env: managed 3.11.15, Windows, native build

## 2026-12-27 18:05 +08:00 — Codex @ Windows

- Based the independent branch on the updated main at cbdf58f. The user
  specification defines the work. No separate issue was created.
- The first tests reproduced a missing particle-target keyword and missing
  public torque and budget imports. Implemented native row-aware accelerations,
  source reductions, surface tractions and detached time analysis. Retained
  explicit missing epochs and exact integer IDs throughout.
- Checked the analytic binary, a moving tetrahedron, branch receipts, event
  logs, 48 random force realizations, 512 irregular free-streaming intervals
  and the three physical output selections described in both specifications.
  Store the replay scripts, aggregate figures and logs locally. Keep particle
  files and machine paths out of version control.
- Review exposed a distant node centre of mass hiding a nearby external
  source. At θ = 0.7, an x acceleration of −99.808 was approximated by +0.198.
  Reproduced failures in 15 regression cases and six standalone vector
  components. Added the geometric opening rule of ADR-075. Recompiled the
  standalone native suite with C++17 and parallel support. All checks passed.
- Next, verify the rebuilt extension and the complete suite, check generated
  documentation and submit ADR-075 with the change for human review.

## 2026-12-27 18:35 +08:00 — Codex @ Windows

- State: review. A compact test with d = 2.81 h exposed a 19.59% acceleration
  error even at θ = 0.001. A separate test put a spline neighbour inside its
  support while the centre of mass lay outside it. Before changing the walk,
  13 new tests and 12 standalone force and potential comparisons failed.
- Recorded the length criterion in ADR-075. Unified the four walks so the
  geometric guard, length bounds and self branch are shared. Check both
  extremes together after a source-length update. The standalone C++17
  suite now passes, as do 270 tests on the independently built wheel.
- The compact test now has relative error below 3 × 10⁻¹⁶. Tested the
  mixed-length bound separately over 1,024 directions, six orders and four
  opening angles. The same 512-star draws give overall relative torque
  errors of 0.002090 and 0.000955 at θ = 0.5. The direct exchange check
  remains at 1.50 × 10⁻¹⁴, without enforcing cancellation.
- Next, finish remeasuring both time endpoints, the independent stress
  budget and all regression checks on the final binary. Leave ADR-075 and
  the proposed changes for human review.
