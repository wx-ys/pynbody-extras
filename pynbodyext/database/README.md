# 保存、复用和恢复

[包导航](../README.md) · [完整用法](../../docs/database.zh-CN.md) · [契约](REFERENCE.md) · [维护指引](AGENTS.md)

给定已加载的文件快照 `sim`，先算再保存可以给测量起一个名字。

```python
from pynbodyext import Database
from pynbodyext.properties import ParamSum

mass = ParamSum("mass")
with Database("analysis.sqlite") as db:
    first = mass.run(sim).save(db, name="mass")
    cached = mass.run(sim, database=db)
    assert cached.from_store and cached.store_ref == first
    original = db.fetch(first)
```

`manual` 只计算，`auto` 优先使用已保存结果，`refresh` 强制计算新版本。
原地修改粒子后应显式刷新或使用新修订。切换 PostgreSQL 只需改变
[连接目标](../sql/README.md)。数据库保留输入描述，加载粒子仍需原文件或已绑定的加载器。

- 重开后通过 `db.snapshots[key].results["mass"]` 查结果，`.load()` 才加载粒子。
- 批量研究用 [Study](study.py)，按输出发现结果用 [results.where](result_queries.py)。
- 元数据确认失败时检查 `DatabasePersistenceError.result_ref`。排除原因并确认该版本已写入后，用 `db.recover(ref)` 重新关联。
