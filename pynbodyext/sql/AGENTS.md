# 接入 SQLAlchemy 方言

[上层约定](../AGENTS.md) · [连接与注入示例](README.md) · [决策](../../docs/adr/0032-flat-packages-and-sql-backends.md)

1. 在 [base.py](base.py) 查看 `SQLBackend`。`open_engine` 返回引擎与可选本地路径，落实只读策略并拒绝无效选项。引擎属于 Database，已有外部引擎的生命周期由调用方管理。
2. [backends.py](backends.py) 按 URL 选择内置实现。项目级插件直接传 `backend=`。从会话取得策略用 `backend_for(session.connection())`，不可另开连接处理同一事务。
3. `begin_registration` 在检查和插入前取得写保留。`begin_snapshot` 在首次读取前固定视图。`bind_limit` 按当前连接返回参数上限。调用方负责提交或回滚。
4. `insert_once` 返回可继续设置 `values`、`returning` 的幂等语句。`replace_pointer` 必须跟[版本写入](store.py)共用一个事务。检查唯一键、外键、64 位树指针和失败后回滚。插件还需支持现有 ORM 查询和 `UPDATE RETURNING`。
5. 对照 [SQLite](sqlite.py) 与 [PostgreSQL](postgresql.py)。仅在打开相应数据库时加载驱动，保持科学包与 SQL 独立。

在仓库根执行 `python -m pytest tests/test_sql_backends.py tests/test_sql_workflows.py tests/test_sqlite_initialization.py tests/test_database_journal.py`。
设置 `PYNBODYEXT_TEST_POSTGRESQL_URL` 可加入 PostgreSQL 实测。使用专用测试库与能创建 schema 的角色，
每个用例仅在随机 schema 中建表并清理。连接信息留在运行环境中。
