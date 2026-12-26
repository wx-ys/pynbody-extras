## 2026-12-17 — Windows / review

### Red to green

- File-backed row-change probes initially saw 6 commits for four catalogue members and 3 for an explicit subhalo. Both now require 1. A binding failure rolls back. Trigger failures before and after insertion preserve the accepted prefix on retry. A 1,002-key probe used pages of 500, 500 and 2.
- The Study loader initially saw only one of two selected recipes. A new evaluation used 8 changed commits and a hit used 4. A failed publication left a successful Run. The new tests see both recipes, 5 and 2 commits respectively and a running Run recoverable by its receipt.
- The driver observer initially lacked file counters and then counted an abandoned savepoint. The new checks cover failed commits, rolled-back changes and isolation. A missing baseline case fails the same-runner comparison. A dry run exercised the common observer in a subprocess.
- The isolated benchmark initially lacked WAL. The two disk modes now pass abrupt-exit recovery with FULL synchronization. The 91 logic cases went from 185 file commits with row changes to zero. Reopen, recovery and concurrency cases still use files.

### 本机核验

- 四个晕的目录登记从 6 次有行变更的文件提交降至 1 次，显式子晕登记从 3 次降至 1 次。验证了绑定失败整体回滚、触发器在插入前后失败时保留已完成前缀并可重试，以及 1,002 个键分为 500、500、2 三页。
- 修复前首个加载器只能看到两个选中配方中的一个，首次计算和缓存命中需要 8 和 4 次写提交，发布失败后 Run 已成功。修复后可见两个配方，分别需要 5 和 2 次，发布失败仍可通过回执恢复。
- 新增驱动计时、保存点回滚和提交失败测试。同机对照缺少旧用例时会报错，已用子进程试跑统一计时插件。两种磁盘日志模式均通过进程异常退出恢复检查。91 项纯逻辑用例中的文件写提交由 185 次降至零，保留文件库集成测试。

### Commands and evidence / 命令和结果

- `uv lock --check`, `python scripts/sync_distribution_versions.py --check`, `ruff check --no-fix pynbodyext`, `python -m mypy pynbodyext` and `python scripts/check_docs.py` passed. Used the underlying commands on Windows because Make was unavailable.
- `python -m pytest -m "not data and not slow" -q` during development passed 2,479 cases with 7 optional skips and 12 deselections.
- `uv run --no-sync --with pandas==3.1.2 python -m pytest -q -rs --tb=short -p scripts.ci_metrics --ci-metrics=full.json --junitxml=full.xml` passed all 2,502 cases in 163.77 s with one existing empty-selection warning. All node durations matched JUnit within 2 ms. Reports stayed outside version control.
- Next / 后续 — Verify the three standard platforms and the Windows paired reports before merging. 合并前核对三平台常规 CI 及 Windows 同机配对报告。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #70](https://github.com/wx-ys/pynbody-extras/pull/70) merged on 2026-12-17 at [`2fe6d59`](https://github.com/wx-ys/pynbody-extras/commit/2fe6d599b69407490069746e77a2035125ff3b4d).
- Verification: Checked the merge against the paired acceptance record and the evidence above. See the [compatibility run](https://github.com/wx-ys/pynbody-extras/actions/runs/50068081915).
