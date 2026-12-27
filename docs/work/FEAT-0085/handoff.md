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

## 2026-12-27 19:15 +08:00 — Codex @ Windows

- Rebuilt the extension in the managed 3.11.15 environment. All 165 new
  cases passed with numerical runtime warnings promoted to errors. The
  complete P3 test command passed 8,517 cases with no skips. The default
  fast command passed 8,435, skipped 11 optional table cases and excluded
  71 data or slow cases. Cross-checked the two reports by test identity.
  Every fast omission passed in the full run.
- Ran the Makefile checks through the managed interpreter. Metadata, lock,
  lint, both type checks, the documentation index, all 11 guide tests and
  catalogue consistency passed. Ran all eight code blocks in each guide
  and checked the 18 paired references. Verified both distributions and
  their source inputs. Isolated core and full installations both reproduced
  the compact pair, sky map, radial bins and high-integer ID budget.
- Remeasured both endpoints with the revised tree. The fixed and spatial
  stellar residuals are 0.585320 and 0.461429. Independent ID intersections
  and 2,048 repeated target comparisons passed. The gas surface residual
  is 0.262508. Changing the walk left the direct matrix, endpoint stocks
  and measured non-gravitational terms unchanged. No residual is assigned.
- A local replay archive contains scripts, aggregate results and figures.
  Reproduced all 51 numerical records from its three snapshot-free checks
  and the stellar summary figure from the aggregates. No particle records,
  machine paths or build products are included in version control.
- Next, submit the branch for human review of ADR-075. Check that the
  required pull request jobs pass on the published commit.

## 2026-12-27 19:16 +08:00 — Codex @ Windows

- Opened [PR #171](https://github.com/wx-ys/pynbody-extras/pull/171) from
  `codex/torque-budget` against `main` at cbdf58f. The submitted code and
  verification notes are at 259b9a2. Linked the review in the work metadata.
- Pending human review of ADR-075, especially the opening criteria for
  softened cells and the separation of surface rates and recorded impulses.
  Retain the review state until a maintainer decides on integration.

## 2026-12-27 22:50 +08:00 — Codex @ Windows

- Reviewed [PR #171](https://github.com/wx-ys/pynbody-extras/pull/171)
  after the maintainer requested integration once the checks pass. The
  numerical changes end at 6770b93. Integrated b2a92df at fe831a4 and
  regenerated the catalogue. Compared the imports, routes, inventory and
  catalogue keys with both parents and their common ancestor. No entries
  were lost in the merge. See ADR-075 for the opening test,
  mixed lengths, derivative order and which historical results to recompute.
- A lopsided node reversed the force outside the geometric exclusion zone.
  Independent pair sums, translated cells and softened series exposed errors
  in the radius test, mixed lengths and rounding of the mass centre.
  The first revision also lost precision converting close points and could
  move an impulse across a sampling edge. Added regressions before fixing
  the respective paths.
- Three layout comparisons failed on the first revision of this review.
  Reproduced the failures locally with fused operations enabled. Use the
  same squared displacement for both layouts. The original cases and new
  native comparisons passed, including serial and parallel builds.
- Checked the circular speed and binding measurements, independent
  force derivatives and several input layouts. Compared the old main
  cbdf58f, submission 170b382 and reviewed kernels on identical inputs.
  Mixed Plummer lengths still cost more than on the old main. The torque
  of a weak perturbation can have order-unity error even when the total
  acceleration is accurate to 0.02%. Use direct sums and vary the angle.
- Passed 653 related checks on 3.11 and 3.14 and again from the
  extracted wheel. Both distributions passed isolated installation
  probes. Replayed the public measurements after integration, including
  the gas surface and 2,048 selected stellar targets.
- Passed the native suite, metadata, lockfile, lint, both type checks,
  discovery and guide checks. Before integration two independent full
  runs passed all 8,624 tests. After integration the default fast run
  passed 8,624 tests with 11 optional skips and 71 marker exclusions.
  The full run with snapshots and optional tables passed 8,706 with
  no skips. The [integration checks](https://github.com/wx-ys/pynbody-extras/actions/runs/52122726298)
  passed. The PR records the final cross-platform and packaging checks.
- Replayed the overlapping selections as one batch per output. All six
  source torque vectors agreed exactly by ID for 257,788 and 257,932 targets.
  The updated stellar residuals are 0.585403 and 0.461611. The gas surface
  residual is 0.262511. Retain the measured terms and unassigned residuals.
- Replayed both local archives in isolation. The simulation archive
  contains only scripts and aggregates. The separate performance archive
  records the three commit IDs and raw timings. Keep raw simulation
  data, native libraries and generated figures out of version control.
