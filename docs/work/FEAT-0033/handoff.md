# FEAT-0033 · Handoff / 交接

## 2026-12-20 · Baseline / 基线

At 0f48836 the import scanner found 157 modules and eight deferred cycles. The eager graph was acyclic. The package and calculator contracts, SQLite initialization and bind-limit tests passed all 29 cases with PYTHONUTF8=1.

## 2026-12-20 · Implementation review / 实现复核

The maintainer chose flat imports with no forwarding modules and requested two verified engines.
[ADR-032](../../adr/0032-flat-packages-and-sql-backends.md) records the decision.
The distribution pair still has a single code owner. The [package map](../../../pynbodyext/README.md)
links to local behavior, maintenance and reference documents.

| Check | Red | Green |
| --- | --- | --- |
| Package navigation | Neither root guide reached a package guide | Both link traversals pass |
| Imports and backend selection | Five failures for the missing flat imports, SQL package and URL support | SubLink imports without pynbody or calculators. Database accepts an injected policy scoped to one engine |
| Stored recipes | A historical Pipeline was no longer recognized when a Study requested refresh | Preserve six explicit wire names. Three pre-move hash fixtures and the original historical Study test pass |
| SQL boundary | Nine model-level type variants bypassed the adapter. Bare PostgreSQL URLs in standalone adapters requested psycopg2 | Shared SQL types and a single default driver rule pass the contract |
| Edge cases | A repeated slash in a Windows drive was treated as a URL. Selection registration bypassed the backend. A 64-bit snapshot number overflowed PostgreSQL INTEGER | Both backends pass the same selection and tree tests. Windows file paths keep their drive |
| Read snapshot | Disabling PostgreSQL snapshot isolation in a local control let page two see a concurrent refresh | A two-page Study pins the original receipts until the next collection on both engines |

On Windows with CPython 3.11.15, SQLAlchemy 2.0.52, psycopg 3.3.10, SQLite 3.50.4 and
a disposable loopback PostgreSQL 16.2 database, the final fast run passed 2,539
tests with 12 deselected. The full run passed 2,551 tests with no skips in 229.66 s.
The ten warnings covered SQLite WAL and a deliberately empty particle selection.
The first full run could not lock the uv build cache. Repeating the packaging checks
with cache access and then rerunning the complete suite succeeded.

Make was unavailable. The corresponding Ruff, mypy (161 source files), version
synchronization, lock, documentation and pytest commands ran separately. Both
distributions built from a clean source copy. The wheel pair passed the file
inventory, native, CSS and dependency checks. Isolated installations outside the
checkout passed both native probes (core and full). The full pair opened SQLite
without psycopg installed. The three quickstart scripts passed.
The import graph has 514 startup edges with zero cycles and 606 total edges
with 78 directed edges inside six deferred groups.

For another run set `PYNBODYEXT_TEST_POSTGRESQL_URL` to a disposable database
with permission to create schemas, then run `python -m pytest -q tests/test_sql_backends.py tests/test_sql_workflows.py`.
Each test creates and drops a fresh schema. Without this setting only SQLite is
selected. The separate PostgreSQL 17 CI service runs both modules.

本轮保留显式持久标识，移除旧 Python 导入路径。两种后端分别验证了重开、只读、并发登记与写入、
跨页一致性、故障恢复和大整数树指针。未进行库间数据迁移。状态为 review，等待架构复核。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #72](https://github.com/wx-ys/pynbody-extras/pull/72) merged on 2026-12-20 at [`05ee218`](https://github.com/wx-ys/pynbody-extras/commit/05ee21859983a3b395d7390de8eb0438a24ab4b1).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
