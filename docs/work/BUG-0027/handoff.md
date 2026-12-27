## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 — Integration review

- State: done
- [PR #174](https://github.com/wx-ys/pynbody-extras/pull/174) encountered a failed interleaved publication during its complete local run. In the original archive fixture, attempt 15 of 30 failed in `pending.replace(INDEX)` with `WinError 5`. The new item existed but the index omitted it.
- Added deterministic cases for access denial, sharing violations, unrelated permission errors and preservation of the previous file. Four failed before the fix and two passed. The complete work-item file passed all 32 cases after the change. The original fixture passed 50 consecutive repeats.
- Real open handles held for 25 and 55 ms reproduced access denial and recovered with the latest metadata. A persistent handle preserved the previous bytes and propagated the error. No failure is suppressed.
- Checks: `uv run --no-sync python -m pytest tests/test_docs_work_items.py`, `uv run --no-sync python scripts/check_docs.py` and a fresh combined run reported in the PR.
- Files: `scripts/render_index.py`, `tests/test_docs_work_items.py` and this paired record.
