# 选择 SQL 后端

[English](README.md) · [包导航](../README.zh-CN.md) · [Database 用法](../database/README.zh-CN.md) · [扩展契约与测试](AGENTS.zh-CN.md)

`Database` 接受本地文件路径、SQLAlchemy URL 字符串或 `sqlalchemy.URL`。
在仓库中用 `uv sync --locked --package pynbodyext --extra postgres` 安装 PostgreSQL 支持。
将 `ANALYSIS_DATABASE_URL` 设为已创建的数据库地址，例如
`postgresql+psycopg://localhost/analysis`。未设置该变量时，示例打开 SQLite。

```python
import os

from pynbodyext import Database

target = os.environ.get("ANALYSIS_DATABASE_URL", "analysis.sqlite")
with Database(target) as db:
    print(db.database_id, db.path)
```

| 行为 | [SQLite](sqlite.py) | [PostgreSQL](postgresql.py) |
| --- | --- | --- |
| 目标 | 文件路径或 `sqlite:///analysis.sqlite` | `postgresql://` 默认使用 psycopg 3 |
| `db.path` | 文件的绝对路径，内存库为 `None` | `None` |
| 只读打开 | 已有文件的只读 URI | 每个事务设为只读 |
| 跨页一致读取 | 查询前显式执行 `BEGIN` | `REPEATABLE READ` |
| 登记 | `BEGIN IMMEDIATE` | 当前 schema 的事务级 advisory lock |
| 维护 | [WAL、检查点与在线备份](../../docs/database.zh-CN.md#本地-sqlite-日志检查点与备份) | 使用 PostgreSQL 运维工具 |

首次可写打开需要建表权限。只读模式跳过初始化。每个数据库独立维护命名空间和历史记录。
切换 URL 不会复制数据。换机器后，要确保登记的快照路径仍可访问，或绑定可定位粒子数据的加载器。

## 查看当前结果和已存版本

`SQLAlchemyResultStore.list_refs()` 返回当前缓存地址。传入 `sim_signature=` 可限定为一个输入。
用 `store.list_versions(ref)` 或 `db.versions(ref)` 按写入顺序列出该地址的全部固定版本，
包括缓存失效后保留的历史版本。

与 `Database` 共用默认表时，当前列表隐藏元数据待确认的版本。
按当前地址查询这些结果会抛出带操作编号的 `RuntimeError`，防止自动复用时误判为未命中并写入新版本。
可通过固定回执调用 `store.fetch(ref)` 检查载荷。若 `result.publication_pending` 为真，
先用 `db.recover(ref)` 恢复写入并重新读取，再复制结果。复用中断不影响原有版本的可用性。
独立存储和其他表前缀仍互相独立。

每次调用只用一个有序游标。存储层读取每条记录的 JSON，核对版本和带类型的键，随后释放载荷。
SQLite 逐行读取，PostgreSQL 驱动通过服务端游标分小批读取。
单条大记录仍可能占用大量内存，返回的列表也会随引用数量增长。
如果只需元数据，可对已有摘要的固定版本调用 `db.describe(ref)`。

PostgreSQL 的服务端游标需要事务。如果传入的 SQLAlchemy 引擎配置了 `AUTOCOMMIT`，
存储层只在本次查询的连接上临时使用默认事务隔离级别。连接归还连接池时，
SQLAlchemy 会恢复引擎原有策略。SQLite 保留原有模式。

## 为单个引擎定制策略

限制元数据分批读取时的参数预算，便于测试跨页读取。

```python
from pynbodyext import Database
from pynbodyext.sql import SQLiteBackend


class SmallBatches(SQLiteBackend):
    def bind_limit(self, connection):
        return min(100, super().bind_limit(connection))


with Database("analysis.sqlite", backend=SmallBatches()) as db:
    print(db.database_id)
```

`backend=` 仅作用于这次打开的引擎及其会话。要实现另一种方言，
继承 [SQLBackend](base.py)，提供与 URL 匹配的 `dialect` 和相应方法。
[SQLAlchemyResultStore](store.py) 保存不可变版本和当前指针。
高层 Database 在同一引擎中联查这些表与元数据。
独立的非 SQL 存储可直接实现 [ResultStore 的六个原语](../calculate/store/AGENTS.zh-CN.md)。
