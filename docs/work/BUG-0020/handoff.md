# BUG-0020 · Handoff / 交接

## 2026-12-13 · Triage

- State: ready
- Done: Reproduced on Windows with CPython 3.11.15 at `30d8098`. See the bilingual fixture and observed results.
- Next: Add a failing assertion that all three artists and their bars use the requested bounds (−3, 4). Compare shared axes and uneven bins.
- Blockers: None for characterization. Review the proposed behavior before implementation.

## 2026-12-13 · Verification

- State: in-progress
- Done: The linear limit and symmetry regressions exposed 17 failures. All 558 image and boundary tests passed with the fix, including uneven grids, independent bars on shared axes, logarithmic scales and contours.
- Next: Review the implementation and integration checks before merge.

## 2026-12-13 · Integration review

- State: review
- Done: Verified against main at `30d8098` on Windows with CPython 3.11.15, pynbody 2.8.0, pandas 3.1.2 and the native extension. Version sync, `uv lock --check`, Ruff, mypy (151 modules), the docs checks and `git diff --check` passed.
- Evidence: `python -m pytest -q -rs --tb=short` passed 2,273 tests including the Gadget and Arepo data cases.
- Next: Check the cross-platform jobs on `codex/fix-particle-measurements-and-triage`. Mark done only after merge and verification.

## 2026-12-13 · Verified on main / 主分支验证

- State: done. [PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) merged at `3cf30f3`.
- Windows, macOS and Ubuntu passed on the [PR](https://github.com/wx-ys/pynbody-extras/actions/runs/49033403651) and [main](https://github.com/wx-ys/pynbody-extras/actions/runs/49036899682). 图元和色条的线性色限测试通过。命名色标另见 [TASK-0007](../TASK-0007/zh-CN.md)。
