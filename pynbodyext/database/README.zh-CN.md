# 保存、复用和恢复结果

[English](README.md) · [包导航](../README.zh-CN.md) · [完整用法](../../docs/database.zh-CN.md) · [保存契约](REFERENCE.zh-CN.md) · [完整英文参考](REFERENCE.md) · [维护指引](AGENTS.zh-CN.md)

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

打开已有分析数据库时，需要具备当前版本要求的表。已确认的 Pipeline 结果必须有覆盖全部声明输出的配方索引。缺少必要信息时会明确报错。请保留原文件，将不再支持的结果从原始快照重新计算并写入新库。详见 [ADR-068](../../docs/adr/0068-scientific-inputs.zh-CN.md)。

名称 `"mass"` 绑定到当前输入的一条计算器签名。重开后，
`db.snapshots[key].results["mass"]` 返回当前版本。即使刷新过结果，
`db.fetch(first)` 仍能读取第一次保存的版本。
`snap.results` 的计数和预览会隐藏待确认的写入。底层存储直接写入的版本即使
缺少摘要也能列出，显示为 `summary unavailable`。

改变测量定义时，请新建计算器或筛选器。`snap.results[mass]`、
`db.results.where(calculator=mass)`、`snap.members[aperture]` 在匹配前会校验
活动参数，包括作用域内的筛选器和变换。要按早先的定义检索，请将保存的
`CalculatorSignature` 传给 `snap.results`，或把可读配方键交给
`db.results.where(calculator=key)`。要读取某个确定的结果版本，使用 `db.fetch(first)`。

`mass.to_signature()` 的 `payload` 只读。用 `mass.to_signature().as_dict(full=True)`
获取可编辑副本。修改副本后，查询和刷新仍使用原配方。如果旧版本曾把测量值写到
被修改的签名下，请用原始粒子和 `mode="refresh"` 重新计算受影响的量。
此前固定的历史版本仍保留当时记录的值。

| 模式 | 使用场景 |
| --- | --- |
| `manual` | 只计算，稍后可以调用 `.save()`。未指定数据库时默认使用此模式。 |
| `auto` | 命中时复用，未命中时计算并保存。传入 `database=db` 时默认使用此模式。 |
| `refresh` | 重新计算并保存新版本。原地修改粒子后，选择此模式或使用新的输入修订号。 |

## 对比已登记的快照

Study 在首次执行前按列校验绑定，并预检需要的根快照。自动模式下，每个单元格在执行时
仍会读取当前缓存指针，项目加载器返回后也会复验计算器。若要固定一组已保存的版本且
无需加载粒子，使用 `collect()`。

读取已保存的质量时无需加载粒子。结果列会掩盖缺失值，每个选择器都对应一项缺失的测量。

```python
with Database("analysis.sqlite") as db:
    study = db.study(objects=db.snapshots, calculations={"mass": mass})
    table = study.collect(missing="keep")
    print(table.column("mass"))
    missing = table.cells(status="missing")
```

在数据库关闭前，可以先查看 `study.plan()`，再用 `study.run(cells=missing)` 补算缺项。
新返回的表会将未选中的单元格标记为 `not_run`。再次调用 `study.collect()` 可汇总完整结果。
每次访问 `study.calculations` 都会得到独立的签名对象。可用
`study.bind_calculators({"mass": mass})` 绑定与已保存签名匹配的计算器实例。

## 查找已保存的图像或体数据

假设数据库里恰有一份符合条件的体数据。先查看轴顺序和字段单位，再决定是否读取数组。

```python
with Database("analysis.sqlite", read_only=True) as db:
    hit = db.volumes.filter(snapshot=99, method="cic", field="values").one()
    print(hit.metadata["axes"], hit.metadata["fields"]["values"])
    summary = db.describe(hit.ref)
    # 需要时再读取。Pipeline 回执指向整份结果，按路径取得对应输出。
    value = db.fetch(hit.ref).value
    for key in hit.output_path:
        value = value[key]
```

`db.images`、`db.volumes` 和 `db.observations` 浏览已确认的当前版本。
每条匹配记录都带有锁定该版本的回执。可将时间步 ID、路径末段或已登记的根快照对象传给
`snapshot`，也可用 `objects` 限定具体输入对象。`field` 指保存的字段名或科学投影图名，
`band` 指线性通道名。`db.describe(ref)` 将直接结果的描述放在 `viz` 中，将
Pipeline 命名输出的描述放在 `viz_outputs` 中。缺少这些键的旧摘要不会出现在上述视图中。
浏览仅查询 SQL 元数据。

默认在数据库内保存数值。若需要外置数组，可导入 [`pynbodyext.viz`](../viz/README.zh-CN.md)，在写入和读取时指定
`codec=viz.HDF5Storage(directory)`。用 `storage="hdf5"` 可筛选外置结果。
只读连接无需配置该编解码器，也无需访问外部文件即可查看摘要。

## 从结果追溯输入

- 浏览[快照对象](objects.py)，用 `db.results.where(...)` 查找[命名输出](result_queries.py)。调用 `snap.load()` 时需要原始粒子数据和相应加载器。
- 查询一次测量使用的[粒子集合](members.py)，或用 [Study](study.py) 在多个已登记对象上执行同一组测量。
- 元数据确认失败时，保留异常携带的两个字段。排除故障并确认版本已写入后，调用 `db.recover(error.result_ref, operation_id=error.operation_id)`。仅凭固定回执只能恢复原生产操作。
- 用 `db.bind_alias(ref, name="mass")` 为已确认的配方命名，不增加版本。名称跟随刷新，固定回执保留原测量。

按[后端指南](../sql/README.zh-CN.md)选择 SQLite 文件路径或 PostgreSQL URL。
每个数据库独立维护历史版本。
