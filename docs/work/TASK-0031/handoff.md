## 2026-12-26 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:


## 2026-12-26 · Codex on Windows

- Implemented the four decisions in the [English](en.md) and
  [Chinese](zh-CN.md) specifications against `afa136d`. The historical
  TASK-0030 ledger retains the disposition at the time of that audit.
- Recorded failing cases before each fix. The JSON cases failed four times,
  long axes and input mutation failed nine times, and crossfades failed
  four times. Independent review found two additional float32 failures
  in the first axis fix. P3 preserves the default resolution behavior.
- Targeted runs passed 65 identity cases, 87 axis and related cases,
  434 image cases and 14 parameter cases. These runs overlap with the
  broader checks. The specifications give the independent reference methods.
- Used the uv environment with Python 3.11.15 and pynbody 2.8.0.
  Run the Windows equivalents of `make check` and `make test-all` from
  the repository root. For a report with individual results, use
  `python -m pytest -q -ra --tb=short --junitxml=results.xml`.
  Compare the unfiltered report with the marker inventory in the test plan.
- Regenerated the catalogue with `scripts/refresh_disclosure.py`. After
  changing the work item, run `scripts/render_index.py` and
  `scripts/check_docs.py`. Use `scripts/check_installation_artifacts.py`
  for the paired artifacts and the isolated core and full probes.
- Review the compatibility notes and verification evidence in the PR.
  On merge record the results, PR number, resolution and completion date
  and regenerate the index.

## 2026-12-26 · Integration in PR #150

- [PR #150](https://github.com/wx-ys/pynbody-extras/pull/150) closes TASK-0031
  on merge. The closing commit changes only the paired specifications,
  metadata, this log and the generated index.
- On Windows the JUnit report matched all 7,811 collected cases with no
  failures or skips. The fast run passed 7,740 cases. Both wheel probes,
  distribution checks, Ruff, both mypy checks and the catalogue check passed.
- All seven [standard jobs on 5cf6d95](https://github.com/wx-ys/pynbody-extras/actions/runs/51932547261)
  passed. Compatibility runs passed 7,734 cases on Windows, 7,733 on macOS
  and 7,726 on Ubuntu. All excluded the 66 data cases exercised locally.
  PostgreSQL passed 43 cases.
- Recheck the closing records with `scripts/render_index.py`,
  `scripts/check_docs.py`, `python -m pytest tests/test_docs_work_items.py
  tests/test_package_guides.py` and `git diff --check`. Retain the completed
  work item for the documented retention period.
