# 维护 SQLAlchemy 后端

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [连接与注入示例](README.zh-CN.md) · [ADR-032](../../docs/adr/0032-flat-packages-and-sql-backends.md)

## 选择与配置引擎

- [包入口](__init__.py)向 Database 和独立调用方导出后端类与 SQL 结果存储。
- [base.py](base.py) 定义 `SQLBackend`。其 `open_engine` 返回由 Database 管理的引擎和可选本地路径。拒绝无效选项，在每个连接上落实只读策略。独立适配器接收外部引擎时，调用方继续管理其生命周期。
- [backends.py](backends.py) 根据 URL 和当前引擎的 `backend=` 参数选择策略。已有 Session 时使用 `backend_for(session.connection())`，保留调用方的事务。
- 对照 [sqlite.py](sqlite.py) 与 [postgresql.py](postgresql.py)。打开 PostgreSQL 引擎时再加载可选驱动。保持科学模块与 SQLAlchemy 独立。

## 保持事务与存储契约

1. 在检查和插入前用 `begin_registration` 取得写保留。分页查询前先调用 `begin_snapshot` 固定视图。用当前连接取得 `bind_limit`。调用方负责提交或回滚。
2. `insert_once` 返回可继续设置 `values`、`returning` 的幂等语句。验证 ORM 查询、外键、唯一约束和 `UPDATE RETURNING`。检查 [types.py](types.py) 中的 64 位树指针和较长的带类型身份键。
3. `replace_pointer` 必须与 [store.py](store.py) 的不可变版本写入共用一个事务。验证失败回滚和重新打开。

## 在仓库根目录运行后端测试

```sh
python -m pytest tests/test_sql_backends.py tests/test_sql_workflows.py tests/test_sql_store.py
python -m pytest tests/test_sqlite_initialization.py tests/test_database_journal.py
```

设置 `PYNBODYEXT_TEST_POSTGRESQL_URL` 后，[后端测试](../../tests/test_sql_backends.py)与[工作流测试](../../tests/test_sql_workflows.py)会加入 PostgreSQL 实测。
使用专用测试库与能创建 schema 的角色。每个用例都会创建并清理随机 schema。凭据留在环境变量中。
