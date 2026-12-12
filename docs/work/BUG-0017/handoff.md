## 2026-12-12 — Windows verification / Windows 验证

- `python -m pytest -q tests/test_study_table.py -k a26` on Windows, CPython 3.11.15.
  Before the fix, 3 failed and 2 passed. Hard links failed with WinError 5
  and cleanup masked a simulated write error with WinError 32. All 5 now pass.
- `python -m pytest -q tests/test_study_table.py tests/test_database_study.py`
  passed 39 tests. The optional pandas projection was skipped because pandas
  was unavailable. Ruff and the StudyTable mypy check passed. Ubuntu and macOS
  still need native runs.

Windows 的 CPython 3.11.15 环境下，A26 修复前 3 项失败、2 项通过，硬链接触发
WinError 5，清理时的 WinError 32 掩盖模拟写入错误。修复后 5 项全部通过。
两个 Study 测试文件合计 39 项通过，缺少 pandas，跳过 1 项可选投影测试。
Ruff 和 StudyTable 的 mypy 检查通过，Ubuntu 和 macOS 仍待原生环境验证。

## 2026-12-13 · Integration check

- State: done
- Done: [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) merged. All five Windows A26 tests passed after three initial failures. Concurrent writers produced one readable table. Failed writes preserved the original.
- Verification: [Windows, Ubuntu and macOS](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298) passed after merge. [TASK-0004](../TASK-0004/handoff.md) records the later 2,195-test Windows run with pandas and both OSF datasets.
- Next: Keep this record through the retention window.
