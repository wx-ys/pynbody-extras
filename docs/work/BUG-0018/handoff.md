# BUG-0018 · Handoff / 交接

## 2026-12-13 · Triage

- State: ready
- Done: Reproduced on Windows with CPython 3.11.15 at `30d8098`. See the bilingual fixture and observed results.
- Next: Add a failing test in `tests/test_pyn_gravity.py` that inspects the actual tree options for both helpers. Compare omitted, constructor-only, method-only and conflicting options, including repeated calls.
- Blockers: None for characterization. Review the proposed behavior before implementation.

## 2026-12-13 · Verification

- State: in-progress
- Done: The seed-3 regression had 15 failures and one pass. All 16 new checks now pass, including order 0 and explicit overrides. Gravity, snapshot and vcirc suites passed 32 tests. An independent native comparison covered 48 combinations of kernel, options, target and quantity. No native implementation or on-disk format changed.
- Next: Review the implementation and integration checks before merge.

## 2026-12-13 · Integration review

- State: review
- Done: Verified against main at `30d8098` on Windows with CPython 3.11.15, pynbody 2.8.0, pandas 3.1.2 and the native extension. Version sync, `uv lock --check`, Ruff, mypy (151 modules), the docs checks and `git diff --check` passed.
- Evidence: `python -m pytest -q -rs --tb=short` passed 2,273 tests including the Gadget and Arepo data cases.
- Next: Check the cross-platform jobs on `codex/fix-particle-measurements-and-triage`. Mark done only after merge and verification.

## 2026-12-13 · Verified on main / 主分支验证

- State: done. [PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) merged at `3cf30f3`.
- Windows, macOS and Ubuntu passed on the [PR](https://github.com/wx-ys/pynbody-extras/actions/runs/49033403651) and [main](https://github.com/wx-ys/pynbody-extras/actions/runs/49036899682). 构造参数和单次调用参数的树引力测试通过。
