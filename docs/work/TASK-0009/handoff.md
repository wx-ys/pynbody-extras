## 2026-12-17 · SQLite registration and CI diagnostics / SQLite 注册与 CI 诊断

### Regression coverage / 回归验证

- Under a concurrent writer, both logical and path registrations failed with `database is locked`. The repository now validates each existing root, view and recipe in a single SELECT. Tests also inject a peer between lookup and write and corrupt stored hierarchy and recipe metadata.
- 其他连接预留写权限时，逻辑输入和路径输入原先均报锁冲突。现有根输入、视图和配方各用一次查询完成校验。测试还覆盖查询后有其他连接抢先写入，以及层级或配方元数据损坏。
- Both Database repeat cases previously requested a writer. A description failure left a partial root. Recovery read the same hierarchy twice. Repeats now take at most two SELECTs for a snapshot and five for a view. The rollback and single hierarchy read checks pass. Two stale particle count cases and a recipe payload changed during registration were also reproduced and fixed.
- 两个 Database 重复登记用例原先都申请写权限，描述写入失败会残留根输入，恢复时会读取两次层级。现有快照最多查询两次，视图最多五次。回滚与单次层级读取检查均已通过。另复现并修复了两种粒子数不一致的选区和等待注册期间发生变化的配方。
- A fixture created an unnecessary root result. A plain copy of a branch template shared the database UUID. Fixtures now share the snapshot file or closed metadata image and isolate every writable database. Four import checks previously scanned the same package six times. They now scan once per mode. Standalone benchmark and metrics tests initially failed on missing modules. They verify transaction counts, phase timings, aggregate counters, privacy and the nested test process's original failure status.
- 目录夹具原先额外生成一个根结果，直接复制分支模板又会共享 UUID。现只共享快照文件或关闭后的元数据镜像，各测试有独立的可写数据库。四项导入检查原先重复扫描六次，现每种模式各扫描一次。基准与统计测试起初因缺少模块失败，现覆盖事务数量、阶段计时、计数汇总、敏感内容排除及子测试进程失败状态。

### Local observations / 本机观测

The same two discovery cases retained all 12 historical receipts and six subhalos. In the preparation portion of the reverse membership case, SELECTs fell from 672 to 514 and BEGIN IMMEDIATE statements from 87 to 26. For composite host keys the counts fell from 592 to 483 and 67 to 25. The read-only portions still executed 15 and eight SELECTs. A reservation can end without any row changes.

两项结果查询仍覆盖 12 个历史回执和 6 个子晕。成员反查准备阶段的 SELECT 从 672 降至 514，BEGIN IMMEDIATE 从 87 降至 26。复合宿主键用例分别从 592 降至 483、从 67 降至 25。只读查询部分仍分别执行 15 和 8 条 SELECT。申请写权限后也可能没有行变更。

```powershell
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
$env:OMP_NUM_THREADS = "2"
.\.venv\Scripts\python.exe scripts/sync_distribution_versions.py --check
uv lock --check
.\.venv\Scripts\python.exe -m ruff check --no-fix pynbodyext
.\.venv\Scripts\python.exe -m mypy pynbodyext
.\.venv\Scripts\python.exe scripts/check_docs.py
.\.venv\Scripts\python.exe -m pytest -m "not data and not slow" -q -rs
uv run --no-sync --with pandas==3.1.2 --default-index https://pypi.org/simple python -m pytest -q -rs --tb=short --durations=30 --durations-min=0.2 -p scripts.ci_metrics --ci-metrics=metrics.json --junitxml=results.xml
.\.venv\Scripts\python.exe -I -S scripts/benchmark_sqlite.py --output sqlite-benchmark.json
```

Windows, Python 3.11.15 and SQLite 3.50.4. The fast run passed 2,462 cases with seven optional pandas skips and 12 deselections. Three additional edge cases were then covered in the focused and full runs. With pandas, data and metrics enabled, all 2,484 tests passed in 177.44 seconds with one existing empty-selection warning. Every case had all three phases and matched JUnit within two milliseconds. The observer recorded 31,580 SELECTs, 2,749 BEGIN IMMEDIATE statements and 5,021 active commit events. Package Ruff, mypy for 156 modules, distribution and lock checks, work-item and whitespace checks passed.

本机使用 Windows、Python 3.11.15 和 SQLite 3.50.4。快速验证通过 2,462 项，因缺少可选 pandas 跳过 7 项，筛除 12 项。随后新增的三个边界用例已纳入专项与全量验证。启用 pandas、真实数据和计时插件后，全部 2,484 项测试通过，耗时 177.44 秒，出现一条已有的空选区警告。所有用例均包含三个阶段，阶段耗时之和与 JUnit 的差异小于两毫秒。共记录 31,580 条 SELECT、2,749 条 BEGIN IMMEDIATE 和 5,021 次活动事务提交事件。包代码 Ruff、156 个模块的 mypy、发行版本、依赖锁、工作项和空白字符检查均通过。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #69](https://github.com/wx-ys/pynbody-extras/pull/69) merged on 2026-12-17 at [`178c369`](https://github.com/wx-ys/pynbody-extras/commit/178c3695ca79c71894fd4ed2141ad518fbf4b286).
- Verification: Checked the merge against the paired acceptance record and the evidence above. See the [compatibility run](https://github.com/wx-ys/pynbody-extras/actions/runs/50061227180).
