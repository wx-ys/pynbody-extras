## 2026-12-12 — Windows, CPython 3.11.15, SQLAlchemy 2.0.52

- State is review. The user chose a full recorded axis with explicit gaps and an optional timeline on Study and StudyTable. See [ADR-027](../../adr/0027-study-timeline-and-batches.md).
- Initially the branch and batch APIs were absent. Two Study key tests rejected readable keys. Five preflight cases showed duplicate input reads or metadata checks. A separate regression demonstrated that an invalid host on the second page escaped catalogue validation. Pagination now shares the normal repository validation.
- For three subhalos on two roots with two columns, initial planning and preflight used six recipe and six root checks. They now use two of each. No particles load in planning or collection. With 100 and 10,000 synthetic subhalos, the first two pages of two entries each took two catalogue page queries. A further 47 SELECTs were needed for the Study metadata and exact object checks.
- Used an isolated source snapshot of commit 244b2af to produce a v1 JSON table and SQLite Study. The new code read both with the same definition digest, mass and pinned receipt. The branch export test deletes the database and opens the JSON in a fresh interpreter without importing SQLAlchemy.
- Both `uv run --no-sync python docs/branch_quickstart.py` and `uv run --no-sync python docs/database_quickstart.py` passed. The branch example measured 6 and 3 solar masses and preserved the unbound snapshot between them.
- No external simulation data, schema migration or cross-batch global snapshot. Check a real TNG catalogue with known branch membership before scientific use.

## 2026-12-12 — Verification

- Windows non-data run including packaging tests passed 2,094 tests with seven optional pandas skips. The additional cross-catalogue host regression was added after collection. The final focused suite including that case passed 140 tests, skipping only the pandas projection.
- `python -m pytest -q tests/test_branch_study.py tests/test_study_batches.py tests/test_study_keys.py tests/test_study_preflight_scaling.py tests/test_database_study.py tests/test_study_table.py tests/test_database_trees.py tests/test_orm_catalogues.py tests/test_package_layers_contract.py tests/test_layering_contract.py`
- Pinned Ruff, mypy, package version checks, the configured uv lock and bilingual documentation passed. The full run stopped after 80 passes at an OSF download timeout. The six external-data tests and Unix platform runs remain unverified.

## 2026-12-13 · Integration check

- State: done
- Done: [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) merged. The example measured 6 and 3 solar masses, retaining the intervening unbound snapshot. Batches retained the original columns. [TASK-0006](../TASK-0006/en.md) covers real TNG membership.
- Verification: [Windows, Ubuntu and macOS](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298) passed after merge. [TASK-0004](../TASK-0004/handoff.md) records the later 2,195-test Windows run with pandas and both OSF datasets.
- Next: Keep this record through the retention window.
