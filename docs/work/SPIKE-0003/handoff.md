# SPIKE-0003 · Handoff / 交接

## 2026-12-13 · Triage

- State: ready
- Done: Reproduced on Windows with CPython 3.11.15 at `30d8098`. See the bilingual fixture and observed results.
- Next: Count SQL and commits only inside `db.register_catalogue` and reproduce a mid-write failure. Check visible rows from a second connection.
- Blockers: None for characterization. Review the proposed behavior before implementation.

## 2026-12-13 · Verification

- State: in-progress
- Done: Before the change, four hierarchy-read regressions failed. For 64 IDs the initial and repeat SELECT counts both fell from 202 to 138. The user confirmed per-object visibility. Three additional red tests reproduced concurrent first registration failures. The registration and database suites now pass 128 tests, including interrupted writes, retries, typed IDs, competing hosts and conflicting bindings. For 64 objects, repeat registration uses 66 SQLite write transactions instead of 64, with zero inserts.
- Next: Review the implementation and integration checks before merge.

## 2026-12-13 · Integration review

- State: review
- Done: Verified against main at `30d8098` on Windows with CPython 3.11.15, pynbody 2.8.0, pandas 3.1.2 and the native extension. Version sync, `uv lock --check`, Ruff, mypy (151 modules), the docs checks and `git diff --check` passed.
- Evidence: `python -m pytest -q -rs --tb=short` passed 2,273 tests including the Gadget and Arepo data cases.
- Next: Check the cross-platform jobs on `codex/fix-particle-measurements-and-triage`. Mark done only after merge and verification.

## 2026-12-13 · Verified on main / 主分支验证

- State: done. [PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) merged at `3cf30f3`.
- Windows, macOS and Ubuntu passed on the [PR](https://github.com/wx-ys/pynbody-extras/actions/runs/49033403651) and [main](https://github.com/wx-ys/pynbody-extras/actions/runs/49036899682). 按对象提交时的中断可见性和重试测试通过。
