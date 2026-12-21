# 保存、复用和恢复结果

[English](README.md) · [包导航](../README.zh-CN.md) · [完整用法](../../docs/database.zh-CN.md) · [行为契约](REFERENCE.md) · [维护指引](AGENTS.zh-CN.md)

给定从文件完整加载的快照 `sim`，先保存总质量，再验证第二次调用复用了同一版本。
[独立示例](../../examples/save_results.py)会自行创建快照。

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

名称 `"mass"` 绑定到当前输入的一条计算器签名。重开后，
`db.snapshots[key].results["mass"]` 返回当前版本。即使刷新过结果，
`db.fetch(first)` 仍能读取第一次保存的版本。

| 模式 | 使用场景 |
| --- | --- |
| `manual` | 只计算，稍后可以调用 `.save()`。未指定数据库时默认使用此模式。 |
| `auto` | 命中时复用，未命中时计算并保存。传入 `database=db` 时默认使用此模式。 |
| `refresh` | 重新计算并保存新版本。原地修改粒子后，选择此模式或使用新的输入修订号。 |

## 从结果追溯输入

- 浏览[快照对象](objects.py)，用 `db.results.where(...)` 查找[命名输出](result_queries.py)。调用 `snap.load()` 时需要原始粒子数据和相应加载器。
- 查询一次测量使用的[粒子集合](members.py)，或用 [Study](study.py) 在多个已登记对象上执行同一组测量。
- 元数据确认失败时，检查 `DatabasePersistenceError.result_ref`。排除故障并确认该版本已写入后，将这份精确回执传给 `db.recover(ref)`。

按[后端指南](../sql/README.zh-CN.md)选择 SQLite 文件路径或 PostgreSQL URL。
每个数据库独立维护历史版本。
