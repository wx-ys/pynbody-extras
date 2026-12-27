## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 11:31 UTC — Codex, implementation and independent checks

- State: in-progress
- Done: linked issue #169 and proposed ADR-078. Added equilibrium grids,
  pure-H balance and relaxation, molecular partitions and shell budgets.
  Reused the gas composition, field, storage and observing paths. Both
  guides and the optional validation scripts run with explicit local inputs.
- Next: complete the final regression suites, update review metadata and
  request human review of the physical conventions and field integration.
- Commands: ran the two new test modules, the existing gas consumers,
  the guide examples in both languages, the repository checks, the
  validation commands in the specification and both installed package
  probes. All 55 new tests pass. An isolated 3.14 run also passed all
  75 equilibrium, table and existing gas-species tests.
- Failing test: collection originally failed for the two missing public
  interfaces. The first fast run also exposed a stale catalogue and an
  import boundary between providers. Three later perturbation checks
  raised KeyError for the missing relaxation time. All were reproduced
  and fixed without weakening existing tests.
- Blockers: none for review. The original Ploeckinger & Schaye (2020)
  file was inaccessible. Its reader was tested with the published layout
  only. The other four photoionization tables and the independent
  collisional catalogue were checked against actual published values.
- Files: see the [guide](../../thermochemistry.md), [evidence](en.md),
  [validation](validate.py) and [aperture comparison](observations.py).
- Env: Windows, Python 3.11.15 and 3.14.7, uv 0.13.9. Data files, build
  products and temporary environments stay outside the patch.

## 2026-12-27 11:39 UTC — Codex, spectral validation

- State: in-progress
- Done: replaced the normalization-only line strength in the optional
  aperture experiment with the O VI transition in Howk et al. (2009).
  Replayed the graph with 12,000 velocity bins for both snapshots. All
  shell, map, transport and fine-table comparisons are unchanged.
  Coarsening from 0.5 to 25 km/s increases the rest equivalent widths by
  3.52% and 3.26% while preserving integrated optical depth.
- Next: finish suite and review checks.
- Commands: run `observations.py` with `--fine` as in the paired specifications.
- Failing test: none. This step improves the physical reference in the
  validation script only.
- Blockers: none.
- Files: `observations.py`, `en.md` and `zh-CN.md`.
- Env: same locked environment as the implementation.

## 2026-12-27 11:42 UTC — Codex, review

- State: review
- Done: opened [PR #172](https://github.com/wx-ys/pynbody-extras/pull/172)
  from `codex/gas-thermochemistry` for issue #169. The physical and
  architectural decision in ADR-078 remains proposed. Two independent
  full data comparisons reproduced every non-timing value. Both installed
  variants reproduced the same hydrogen and O VI budgets and relaxation time.
- Next: human review of the decision, in particular the unit and rate
  conventions, EOS treatment, shared field alignment and external file
  identity. See the PR for final local and continuous integration results.
- Commands: the equivalents of `make check` and `make test-all`, the
  optional full test configuration, both installed package probes and
  the documented data comparisons.
- Failing test: the original collection, catalogue, import-boundary and
  relaxation-time failures are resolved.
- Blockers: none for review. Retain the stated limitation on the
  unverified original Table 6 data file.
- Files: FEAT-0088, ADR-078 and the paired thermochemistry guides.
- Env: isolated worktree from `cbdf58f`. No dependency or lockfile changes.

## 2026-12-27 12:35 UTC — Codex, second review and completion

- The maintainer requested a full review and integration of PR #172 after
  successful testing. Retain FEAT-0088 for the usual review window.
- The review reproduced 18 failing parameter cases before the fixes in
  `dfd77f3`. A further comoving-coordinate case checked column, sightline,
  mass and transport consistency. All 74 new tests passed. The separate
  3.14 run passed 94 tests including stored gas species. Both guide versions
  executed. A catalogue check caught a stale guide section and a source
  line. The refreshed catalogue passed the commit hook.
- Repeated the full grid, collisional and two-snapshot comparisons with
  `validate.py`. All non-timing statistics matched. Replayed both 100 kpc
  apertures with `observations.py` and checked all 18 UV background pairs
  and the high-precision atomic and molecular controls in the outcome.
- See [PR #172](https://github.com/wx-ys/pynbody-extras/pull/172) for the
  final repository, installation and CI results. Preserve the limitation
  on the original molecular table recorded above.

## 2026-12-27 12:55 UTC — Codex, cross-platform verification

- P0, P1 and P3 passed at `3c868c0`. On 64-bit Arm two existing P2
  comparisons failed for a large common velocity offset. An isolated
  build of the original kernel using a fused multiply-add in the weighted
  numerator reproduced both errors in 54 and 60 of 63 apertures.
- Seven of eight additional controls from BUG-0026 failed before the fix.
  Applied only the six implementation and three test files from
  `519b50516c2a0048481f1445004e06b26294c893`. All nine match that revision.
  The rebuilt projection kernel passed 69 tests with unchanged tolerances
  across both projected suites, numerical kernels and package layers.
- Rebuild the native module before running the full suite. The PR records
  the final installation and hosted results. No change to thermal models,
  particle membership, recipe identities or the aperture fit.
