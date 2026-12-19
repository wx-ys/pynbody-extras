# SQL 后端

[包导航](../README.md) · [Database 用法](../database/README.md) · [扩展契约与测试](AGENTS.md)

`Database` 接受文件路径、SQLAlchemy URL 字符串或 `sqlalchemy.URL`。
在仓库中用 `uv sync --locked --package pynbodyext --extra postgres` 安装 PostgreSQL 支持。
以下示例从环境变量读取已创建的数据库地址，例如 `postgresql+psycopg://localhost/analysis`。
凭据由部署环境提供。

```python
import os
from pynbodyext import Database

for target in ("analysis.sqlite", os.environ["ANALYSIS_DATABASE_URL"]):
    with Database(target) as db:
        print(db.database_id, db.path)
```

| 行为 | SQLite | PostgreSQL |
| --- | --- | --- |
| 目标 | 文件路径或 `sqlite:///analysis.sqlite` | `postgresql://` 默认使用 psycopg 3 |
| `db.path` | 文件的绝对路径 | `None` |
| 只读打开 | 已有文件的只读 URI | 每个事务设为只读 |
| 一致读取 | 在首条查询前显式开始事务 | `REPEATABLE READ` |
| 同一命名空间内登记 | `BEGIN IMMEDIATE` | 当前 schema 的事务级 advisory lock |
| 维护 | [WAL、检查点与在线备份](../../docs/database.zh-CN.md#本地-sqlite-日志检查点与备份) | 使用 PostgreSQL 的运维工具 |

首次可写打开需要建表权限。只读模式不建表。数据库保留快照位置，换机器加载粒子时需重新绑定可用的路径。
两个后端独立维护命名空间和历史记录。切换 URL 不会复制数据。

## 插入自己的策略

例如，将单条 SQL 的参数预算限制在 100 以内，便于测试跨批次读取。

```python
from pynbodyext import Database
from pynbodyext.sql import SQLiteBackend

class SmallBatches(SQLiteBackend):
    def bind_limit(self, connection):
        return min(100, super().bind_limit(connection))

with Database("analysis.sqlite", backend=SmallBatches()) as db:
    print(db.database_id)
```

`backend=` 仅作用于这次打开的引擎及其会话。要实现另一种 SQLAlchemy 方言，
继承 [SQLBackend](base.py)，提供与 URL 匹配的 `dialect` 和相应方法。
要增加非 SQL 存储，可独立实现 [ResultStore](../calculate/store/AGENTS.md) 的六个原语。
高层 Database 需要在同一 SQL 引擎里联查元数据、当前指针与版本表。
