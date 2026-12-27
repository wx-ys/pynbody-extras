## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 — Implementation and scientific review

- Started from `8eea79f` on a dedicated worktree for issue #166. Read the
  published equations and method comparisons recorded in ADR-076. Developed
  the implementation independently. No additional runtime dependency.
- First failure evidence came from the absent `density_steepening` profile
  method and the missing `splashback_events` import. The velocity and
  directional controls exposed missing frame and support parameters.
  Three position-only tests initially failed on `include_velocity`.
- Added a spherical profile Post and detached history functions, preserving
  query provenance and using the existing physical units, filters and branch
  axis. Reused the first-hit and nearest-direction kernels. A sample can omit
  velocities explicitly. The default still measures both vectors.
- Review found false gaps at a decimal cadence limit, a lost growth endpoint,
  a clipped future confirmation interval, weak temporal support, a changed
  query order after deduplication and a missing indication of censored tracks.
  Regression tests cover these cases. Keep the reversible frame in a Pipeline.
- The physical controls, local inputs and limits on interpretation are
  recorded in the paired verification sections. The standalone example
  recovers a 110 kpc truncation and a separate first-apocentre distribution.
  Local data cover at most two outputs per halo, so no orbital radius or
  accretion trend can be inferred for those objects.
- Commands include `uv run --no-sync python examples/splashback.py`,
  `uv run --no-sync python -m pytest -q tests/test_halo_steepening.py tests/test_splashback*.py`,
  `uv run --no-sync python scripts/refresh_disclosure.py` and
  `uv run --no-sync python scripts/build_disclosure.py --audit-docs`.
  Run each test file explicitly where the shell does not expand globs.
- Next, synchronize concurrent changes on main, repeat repository checks
  and request review. The design and the scientific selection criteria
  require human review before merge.

## 2026-12-27 18:27 +08:00 — Scientific and integration review

- State is `review` for issue #166, with ADR-076 proposed for human review.
  The branch includes the updates through `cbdf58f`. The input checkout
  remains separate. Changes cover the profile Post, detached histories,
  shared kernels and position-only particle queries.
- Reproduced an attempted velocity read in six-dimensional mixing. Added
  a guard and checked the other consumers of particle velocities. A saved
  eleven-output branch recovers both first apocentres, the query order and
  the original receipt after closing the database.
- New failing controls showed that a clipped slope search removed the
  truncation interval, a wide time kernel bridged an interrupted branch
  and unequal length roundoff reversed an angular tie. Estimate truncation
  support independently, stop smoothing at a break and use the same unit
  axes for event assignment and solid angles. The regression tests pass.
- A 4,100-ID tuple allocated 4,101 encoding objects. Reducing this to one
  preserves the payload, validation of changed fields, mixed scalar types
  and registered node references. All 30 pre-change query, filter and
  pipeline signatures matched after the change, including full hashes and
  reconstruction flags. The 32,768-particle joint control also reproduces
  the original results including bootstrap intervals.
- Verification covers 108 smooth models, 66 measured profile settings,
  162 shape and fit-range choices and a separate selection experiment.
  See the paired verification sections for the findings and the limits
  of the local data. No raw simulation or private identifiers are tracked.
- Commands used the managed environment and the individual `make check`
  steps. Run `uv run --no-sync python -m pytest -m "not data and not slow"`
  for quick checks and `uv run --no-sync python -m pytest` for all markers.
  For the additional table conversions use the temporary dependency from
  the full-suite workflow. Two source-package setup errors in an empty
  offline build cache disappeared with the regular build cache. No test
  was removed or changed to bypass a failure.
- Results include 8,349 fast passes, 11 optional skips and 71
  deselections. The complete run with table conversions passed 8,431 tests
  with no skips. The type checks, lock, formatting of new files, paired
  documentation, catalogue and installation checks passed. Both isolated
  installations ran the example. All 519 packaged source and resource files
  matched the reviewed tree, allowing for text line endings.
- Next, review the orbital selection, the density model assumptions and
  the shared encoding change before merge. Keep the work item open for
  review. The local trajectories span only two adjacent outputs at most.

## 2026-12-27 — Scientific review and integration of PR #170

- The maintainer requested another review, direct fixes and integration
  after validation. The five automatic checks passed on `654dfac`.
  This follow-up completes the paired outcomes for issue #166. Keep the
  item in `docs/work/` for the retention period.
- Review reproduced false minima from shell averaging, rounded shell
  and count thresholds, a periodic cut applied in the wrong units,
  a coverage test at the wrong time, inconsistent velocity reversals,
  a missed exterior passage, a rounded angular threshold, a gap outside
  the growth interval and changes to exact CDF jumps. Replaying the new
  cases against `654dfac` reproduced 27 failures. A further control
  caught underflow of tiny positive weights during the repair.
- The six focused files now pass 107 tests. For example, run
  `uv run --no-sync python -m pytest -k "splashback or halo_steepening"`.
  All 30 pre-change recipe controls replayed without a signature or
  observation difference.
- The paired verification sections record 6,300 irregular shell controls,
  an independent check of 57,344 particle histories and a nine-output
  sample of halo 274. The extra outputs permit a sparse-cadence check.
  They give no converged present-day orbital radius. No simulation files
  or real particle identifiers are included.
- An intermediate suite run detected a stale guide in the installed
  catalogue after the guide was edited. Regenerating it with
  `uv run --no-sync python scripts/refresh_disclosure.py` and repeating
  the check and all nine disclosure tests resolved the mismatch.
  Use the commands in the preceding entry for the complete suite.
  Final test totals and checks for the integration revision belong in PR #170.

## 2026-12-27 · Further verification in PR #170

- The controlled count experiment separates a fixed-grid interval from
  error in the continuous slope minimum. The paired specifications give
  the settings and the effect of radial refinement.
- Checked the velocity convention on all nine available halo outputs.
  Centre-velocity estimates change the selected set. The relaxed time
  step remains a sensitivity check only.
- Independent empirical CDF and spherical triangle calculations agree
  with the resampling and piecewise volume statistics.
- The extended checks also exposed a pre-existing projected velocity
  precision failure. Track the separate correction in
  [BUG-0026](../BUG-0026/en.md). Final suite counts belong in the PR.
