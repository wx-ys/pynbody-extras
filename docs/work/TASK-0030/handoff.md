## 2026-12-26 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:


## 2026-12-26 · Windows implementation and independent review

The maintainer requested P0 through P3 against 4af5846. The linked bilingual
specifications contain the numerical evidence, scope ledger and known limits.
ADR-070 records the proposed calculator and native decisions for human review.

- Regressions before repairs included 16 failing composition tests, 15 runtime
  failures, 14 store failures, 19 native Python failures, 13 projection failures,
  13 product failures and 11 script failures. Runs overlap and include different
  inputs. They are evidence of specific faults, not an aggregate defect count.
- After the first repairs, independent checks exposed grid writes through NumPy,
  nonfinite mask fill values, shifts outside the storage range, heterogeneous
  weights, tiny projection paths and masked mass ordering. Added failing tests
  for each. The extra native cases include adjacent float faces in both
  directions and equal chords with non-power-of-two lengths.
- The first fast run loaded old generated metadata and scalar handling.
  Its eleven failed cases passed in a 140-test rerun. A subsequent check
  caught an unnecessary mask allocation and passed 68 related tests
  after switching to the existing mask.
- Native gravity tests passed with MSVC and OpenMP. The preceding reference
  comparison used fixed seed 34, 1,200 particles and 900 external targets.
  After the ray fix, another 253 image and projection checks passed with the
  rebuilt extension.
- The new review groups refer to their baseline locations in audit.csv.
  Retain the original data and stores. No old database migration is required
  to review this PR.


## 2026-12-26 · Verification of cfec384

- Verified two complete Windows pytest runs with identical sets of 7,785
  passing test IDs. The last run used the explicit array type guard.
  No skips, failures or errors. The 13 warnings are listed in both specs.
- Used the uv-managed Python 3.11.15 environment with OpenMP. Ran
  `python -m pytest -q -ra --tb=short` without exclusions, and checked
  the JUnit counts against the collected markers. The full run includes
  all 7,714 fast cases, 66 data-backed cases and five slow cases.
- Ran distribution version checks, `uv lock --check`, Ruff, both mypy
  commands, `scripts/check_docs.py`, `scripts/refresh_disclosure.py --check`,
  `git diff --check` and the commit hooks. Checked the installed core and
  full wheels in an isolated environment. Used the installed package for
  the independent numerical checks described in the specifications.
- Next step is maintainer review of ADR-070 and the linked regressions.
  Record completion, resolution and the PR number on merge.
