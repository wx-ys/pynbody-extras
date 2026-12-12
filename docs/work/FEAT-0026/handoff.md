## 2026-12-12 — review

The pure tests initially failed to import `particle_overlap`. Both original database scenarios raised `AttributeError` on `Halo.overlap` and `Input.overlap`. The shared input description now also serves Study, calculator execution and catalogue registration. An additional test checks corrupted selection metadata.

Run `python -m pytest -q tests/test_particle_overlap.py tests/test_database_overlap.py`. Review [ADR-026](../../adr/0026-particle-overlap-and-sublink.md) before merge.

纯计算测试起初因缺少 `particle_overlap` 无法导入。数据库用例分别复现 Halo 和 Input 缺少 overlap。Study、计算执行和目录登记已共用同一个输入描述接口，另有用例检查选集元数据损坏的情形。合并前需人工评审 ADR-026。

Windows with SQLAlchemy 2.0.52 passed all 12 feature tests and the 5 changed modules passed Ruff and mypy. The first broader database run passed 124 tests and skipped 4. Two Study exports hit the Windows hard-link restriction during publication, tracked separately.

Windows 与 SQLAlchemy 2.0.52 环境中，12 项功能测试全部通过，5 个改动模块的 Ruff 与 mypy 检查通过。首次扩大数据库回归范围后，124 项通过、4 项跳过，另有两项 Study 导出受 Windows 硬链接限制影响，由平台工作项单独处理。

## 2026-12-12 — Integration check

The Windows export failures are resolved under BUG-0017. The non-data regression suite passed with SQLAlchemy 2.0.52, excluding seven optional pandas projections.
Windows 导出问题已由 BUG-0017 修复。已在 SQLAlchemy 2.0.52 下复验，无外部数据的用例通过，七项可选 pandas 投影除外。

## 2026-12-13 · Integration check

- State: done
- Done: [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) merged. The 12 overlap tests passed. The read-only host and subhalo comparison computed both fractions without loading particles.
- Verification: [Windows, Ubuntu and macOS](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298) passed after merge. [TASK-0004](../TASK-0004/handoff.md) records the later 2,195-test Windows run with pandas and both OSF datasets.
- Next: Keep this record through the retention window.
