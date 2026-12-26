## 2026-12-17 · Review / 待审核

[English](en.md) · [中文](zh-CN.md)

### Reproduction and change / 复现与改动

The first seven SQLite cases yielded six failures. A CREATE preceded BEGIN for each of the three owners. A failure while creating the result pointer table left earlier DDL behind. Reopen attempted an insert. Three simultaneous openers raced to create the same table. The revised initializer passed those cases and additional attached-schema and explicit autocommit checks. A follow-up query-only probe failed on a mapped schema before the dialect-aware existence check was added. All nine initialization cases now pass.

首轮七个 SQLite 用例有六个失败。三种入口都先建表后开事务，结果指针表创建失败后仍残留已建的表，重开时重复尝试写入，三个连接并发打开还会重复建同一张表。修复后补充了附加库和自动提交配置检查。只读映射库的重开测试又复现了误申请写锁的问题，已交由数据库方言核对真实表名。九项初始化用例均通过。

Both fixture checks initially lacked the new URLs. The session now holds only empty schema bytes and each test writes its own files. Across the same 408 tests selected by CI in six existing ORM modules, the observed count of file-backed CREATE statements in the pytest process fell from 8,008 to 52. The bind-limit case first produced eight runs instead of one. A single Pipeline now retains all nine origins with one run. Keep separate transactions where tests exercise history, aliases, concurrency or recovery.

两个夹具用例起初缺少新 URL。现在会话只保留空表结构的字节，每个测试写入各自的文件。按 CI 条件选取的六个已有 ORM 模块共 408 项测试，pytest 主进程内文件型 CREATE 语句从 8,008 条降至 52 条。绑定上限测试起初产生八次运行，改为一次 Pipeline 后仍覆盖九个来源。涉及历史版本、别名、并发和恢复的验证保留各自事务。

### Validation / 验证

```powershell
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
$env:OMP_NUM_THREADS = "2"
.\.venv\Scripts\python.exe scripts/sync_distribution_versions.py --check
uv lock --check
.\.venv\Scripts\python.exe -m ruff check --no-fix pynbodyext
.\.venv\Scripts\python.exe -m mypy pynbodyext
.\.venv\Scripts\python.exe scripts/check_docs.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_sqlite_initialization.py tests/test_orm_fixtures.py tests/test_database_bind_limits.py tests/test_sql_store.py tests/test_catalogue_transactions.py tests/test_layering_contract.py tests/test_package_layers_contract.py
.\.venv\Scripts\python.exe -m pytest -m "not data and not slow" -q -rs
uv run --no-sync --with pandas==3.1.2 --default-index https://pypi.org/simple python -m pytest -q -rs --tb=short --durations=30 --durations-min=0.2
```

Windows, Python 3.11.15, SQLite 3.50.4, SQLAlchemy 2.0.52. The trace showed 51 CREATE statements and the namespace insert in one transaction. Twelve five-way first-open races each produced one UUID and passed integrity and foreign key checks. A complete database reopened while a different connection held a write reservation.

本机跟踪确认，51 条建表和建索引语句与首次命名空间写入在一个事务内完成。12 组首次打开测试每组并发五个连接，各组均得到唯一 UUID，完整性与外键检查均通过。另一个连接已预留写权限时，完整数据库仍能重开。

The 68 focused tests passed. The fast run passed 2,446 tests with seven optional pandas skips and 12 deselections. The final run with pandas and data passed 2,465 tests in 166.68 seconds with one existing empty-selection warning. The JUnit file recorded all 2,465 cases. Distribution and lock checks, package Ruff, mypy for 156 modules, work-item validation and whitespace checks passed.

专项测试通过 68 项。快速测试通过 2,446 项，跳过 7 项可选 pandas 测试，筛除 12 项。最终全量测试启用 pandas 和测试数据，2,465 项全部通过，用时 166.68 秒，出现一条已有的空选区警告。JUnit 文件记录了全部用例。发行版本、依赖锁、包代码 Ruff、156 个模块的 mypy、工作项与空白字符检查均通过。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #68](https://github.com/wx-ys/pynbody-extras/pull/68) merged on 2026-12-17 at [`1d6d179`](https://github.com/wx-ys/pynbody-extras/commit/1d6d179706ae142fc48552d938b94d7a961fa128).
- Verification: Checked the merge against the paired acceptance record and the evidence above. See the [compatibility run](https://github.com/wx-ys/pynbody-extras/actions/runs/49850401519).
