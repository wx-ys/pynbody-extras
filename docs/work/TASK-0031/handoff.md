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
