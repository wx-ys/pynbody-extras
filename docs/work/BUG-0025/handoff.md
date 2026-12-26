## 2026-12-26 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-26 · Reproduction on Windows

- State: in-progress. Issue #151, base 6e72b32.
- CPython 3.14.10 reproduced the missing doc argument during collection of tests/test_projected_kinematics.py. A process-local field correction exposed the missing mode annotation on ShiftPosTo. Both original imports work on 3.11.15.
- Next: verify parameter and inheritance contracts and implement P0 through P3.

## 2026-12-26 · Implementation and review

- Added a regression without future annotations. Both cases failed on the missing field doc. With only that fixed, the inherited-role test failed on the missing distance annotation. Both cases and the parameter tests then passed on CPython 3.11.15 and 3.14.10.
- P2 preflight exposed seven version-dependent enum signatures. The new API test failed on the enum factory arguments on 3.11 and on values on 3.14. Use the standard enum lookup signature in both generated views.
- A local workflow check first reported only workflow_dispatch. The revised YAML passed checks of triggers, versions, suites, installation probes and SQLite guards. The P0 selection ran in a separate uv environment using Python 3.14.10.
- Windows checks: distribution version sync, uv lock --check, Ruff and both mypy commands passed. Refresh the paired API inventory and offline catalogue after changes to source lines. Inspect the PR checks and manual P2/P3 jobs before merge.
- Next: record final test results and review hosted timings. No version or dependency change.

## 2026-12-26 · Windows location preflight

- On 3.14, /relocated/snap lacked a Windows drive and failed the absolute-path contract in the ORM job test. The study test passed while loading snap2 instead of the alias, as a new loader assertion demonstrated.
- Both successful-load fixtures now use absolute paths under tmp_path and select the requested URI explicitly. The loader validation and negative tests are unchanged.
- The first commit hook tried to rebuild an extension in use by the suite. Run the same hooks with UV_NO_SYNC=1 against the installed environment.

## 2026-12-26 · Verify the isolated jobs

- An isolated source tree exposed a native dependency in the new enum test. Check CachePolicy in P0 and keep the separate KernelKind test in compiled jobs. The same P0 commands then passed 140 cases on each of 3.11, 3.12, 3.13 and 3.14, with five native modules skipped during collection.
- The first Windows 3.11 full run found the stale audit and catalogue during development. Both passed after regeneration. The fast suite passed 7,743 cases before splitting the native enum check. Both enum checks passed independently afterwards.
- In a fresh 3.14.7 native build, P2 initially found the two generated-file differences and the drive-less location. Rechecking all six affected modules passed 183 cases. Eleven optional pandas cases need the P3 environment.
- The wheel pair and sdist inspection passed. Isolated mode ignores PYTHONUTF8, so specify -X utf8 on both wheel probes. Core without SQLAlchemy and full with SQLAlchemy both passed. A temporary local PostgreSQL 17.12 instance exercised the two backend files with SQLite, 43 passed. The server was stopped.
- Next: review the pull request checks and the manual cross-platform and full jobs. Keep the optional SQLite performance comparisons off for this validation.
