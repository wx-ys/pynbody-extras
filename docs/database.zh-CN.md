# 保存和复用计算结果

[English](database.md) · [可运行示例](../examples/save_results.py) · [主分支示例](../examples/follow_branch.py)

用 Calculator 计算，用 Result 查看输出，用 Database 保存和查找。Database 在
SQLite 或 PostgreSQL 中保存结果和输入描述。粒子文件仍在原位置。

完整的 `pynbodyext` 安装包含 SQLAlchemy。使用轻量 `pynbodyext-core` 时，需要启用
`store` extra 才能使用 Database。纯计算不需要 SQLAlchemy。仓库开发环境可通过
`make setup` 准备虚拟环境。

## 选择后端

本地文件直接用 `Database("analysis.sqlite")`。使用 PostgreSQL 时安装 `postgres` 扩展，
例如在仓库运行 `uv sync --locked --package pynbodyext --extra postgres`。
将环境变量 `ANALYSIS_DATABASE_URL` 指向已创建的数据库，例如
`postgresql+psycopg://localhost/analysis`。首次可写打开会在选定的 schema 中建表，需要相应权限。

```python
import os
from pynbodyext import Database

with Database(os.environ["ANALYSIS_DATABASE_URL"]) as db:
    print(db.database_id)
```

`postgresql://` 默认使用 psycopg 3。也可以传 SQLAlchemy URL 对象。
只读打开跳过建表，PostgreSQL 的每个事务均设为只读。文件日志、检查点和在线文件备份仅适用于 SQLite。
切换连接目标不会复制数据。更多示例见 [SQL 后端与插件](../pynbodyext/sql/README.zh-CN.md)。

打开已有分析库时，即使只读也要求具备当前版本的全部表。缺表会抛出 `RuntimeError`。
请保留原库，用原始快照在新库中重新计算已不支持的记录。详见 [ADR-068](adr/0068-scientific-inputs.zh-CN.md)。

从下面的首次计算到登记自定义加载器，各段 Notebook 代码复用同一个打开的 `db`。
请换成你的快照路径和文件名。若想直接运行自建数据示例，可用 [save_results.py](../examples/save_results.py)。

## 先计算，再保存

```python
import pynbody
import pynbodyext as pe
from pynbodyext.properties import ParamSum

sim = pynbody.load('/data/snapshot_099')
sim.physical_units()
cc = ParamSum('mass')
res = cc.run(sim)

db = pe.Database('analysis.sqlite')
ref = res.save(db, name='total_mass')
snap = db.snapshots['snapshot_099']
saved = snap.results['total_mass']
print(saved.value)
print(saved.calculator)
particles = snap.load()
```

`Database(...)` 初始化新库。`save()` 登记输入与计算器签名，并编码保存结果。返回值是固定到
该版本的 `RecordRef`，也可通过 `res.store_ref` 访问。`run()` 已经捕获输入身份和
计算器 signature，因此删除原来的粒子对象后仍可保存结果。

`name` 可以省略，直接用计算器精确查询：

```python
saved = snap.results[cc]
```

一个输入内，一个别名绑定一个计算器 signature。将同一别名用于另一个计算会报
冲突。展示名和短 hash 不决定缓存身份。能重建已登记计算器类型时，
`saved.calculator` 返回可运行的计算器；否则返回 `None`，数值和已存 signature
仍可查看。

## 从可读键重建计算器，再查哪些对象算过它

```python
from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.filters import Sphere

aperture = ParamSum("mass").filter(Sphere("30 kpc"))
key = aperture.signature_key
print(key)
assert CalculatorBase.from_key(key).to_signature().hash == aperture.to_signature().hash
matching = db.results.where(calculator=key)
```

在新进程中，先导入受信的计算器定义模块。键本身携带参数，无需原数据库或目录。
存储仍用原有完整哈希。按键查元数据不会调用构造函数。匿名函数、只保留摘要的大数组、
未注册类型或不匹配的版本会明确报错。自定义计算器应声明稳定的 `signature_name`，
科学定义改变时更新 `signature_version`。

签名的 JSON 格式为 `pynbodyext.calculator.signature/v2`。签名数据只读，可用
`aperture.to_signature().as_dict(full=True)` 获取可编辑的副本。使用 v1 签名或已移除
计算器路径的配方，需要根据可信定义重新构建。只要数据库和载荷格式仍受支持，
仍能通过 `db.fetch(ref)` 读取固定版本的结果。详见 [ADR-067](adr/0067-framework-boundaries.zh-CN.md)。

## 分次保存同一条径向剖面

先选定坐标系。下面假设粒子已经以目标天体为中心。每次显式保存都冻结查询缓存的当前内容。

```python
profile = Bin1D("r", vmin=0, vmax="30 kpc", nbins=30)
run = profile.run(sim, mode="manual")
mass = run.value["mass.sum"]
v1 = run.save(db)
density = run.value["density"]
stars = run.value.star["count"]
v2 = run.save(db)

print(db.describe(v2)["grids"])
assert db.fetch(v1).value.keys() == ["mass.sum"]
grid = db.fetch(v2).value
print(grid.keys(), grid.subsets["star"]["count"])
grid.plot("r", "density")
```

同一个网格只写一组坐标，保存已算出的量和依赖量，例如计算密度时用到的壳层体积。
用 `db.describe(ref)` 可以先查看字段和单位，再决定是否读取数组。`density` 和
`mass.density` 指向同一份 `mass.sum.density`。子样本共用母坐标。旧版本中没有的量
会抛出 `KeyError`，后一次保存不会向前补齐字段。对象和计算器相同时，各版本的字段仍可不同。

自动缓存时，运行前用 `with_active` 指定所需字段。这样能在临时坐标变换撤销前完成测量。
运行结束后才做的懒查询会使用那一刻的粒子坐标。

```python
x = Bin1D("x", vmin="-15 kpc", vmax="15 kpc", nbins=128)
y = Bin1D("y", vmin="-15 kpc", vmax="15 kpc", nbins=128)
image = (x @ y).with_active(["mass.sum", "count"])
ref_map = image.run(snap).store_ref
saved_map = db.fetch(ref_map).value
saved_map.imshow("mass.sum", cmap="magma")
saved_map.imshow("count", cmap="viridis")
```

缓存命中返回脱离粒子的 `SavedBins`。未声明预计算项且尚未查询时，自动保存可能只有坐标。
手上还有实时结果时，继续查询后再次保存即可。只有存档时，可用手动模式重跑，
也可用 `with_active` 明确声明所需字段。改变预计算列表或顺序会改变身份。旧签名没有
记录的预计算项无法反推。参见[架构与批量分析说明](design/calculator-data-2026-12-12.zh-CN.md)。

## 让重复计算使用数据库

```python
with db.use(mode='auto'):
    first = cc.run(sim)
    again = cc.run(sim)
    assert again.from_store

    fresh = cc.run(sim, mode='refresh')
    assert fresh.store_ref != first.store_ref

old = db.fetch(first.store_ref)
versions = db.versions(first.store_ref)
```

| 模式 | 读取已存结果 | 保存新算结果 |
| --- | --- | --- |
| `manual` | 否 | 显式调用 `res.save()` 才保存 |
| `auto` | 输入和计算完全匹配时读取 | 未命中后计算并保存 |
| `refresh` | 否，重新计算 | 保存为新版本 |

没有数据库或上下文时，`cc.run(sim)` 默认 manual。`db.use()` 默认 auto。
显式 `database=db` 或数据库对象输入在没有适用上下文时默认 auto；有适用上下文则
使用其模式。单次显式 `mode` 优先。

```python
res = cc.run(sim, database=db, mode='auto')

with db.use(mode='manual'):
    res = cc.run(sim)
    ref = res.save(name='total_mass')
```

不带参数的 `save()` 使用当前上下文或 Result 已绑定的数据库；都没有时请传
`save(db)`。关闭数据库后，已解码的数值仍可使用，后续数据库操作需要打开的
Database。退出上下文会恢复外层设置，发生异常时也一样。

每次成功的显式 save 都产生新版本。auto 命中复用已有版本，refresh 后仍可读取
旧引用。`snap.results[cc]` 在结果不存在时抛出 `KeyError`，不会自动计算。

## 浏览对象、重载粒子

```python
db.snapshots                         # 已登记的快照
snap = db.snapshots['snapshot_099']
snap.results                         # 已存结果摘要
snap.load()                          # pynbody 粒子
```

集合展示只读取元数据，不加载粒子或解码结果数组。通过低层 store 写入的已登记
输入结果仍会列出；没有摘要的结果标为 `summary unavailable`，不会为补摘要读取载荷。
集合列出已登记对象，不扫描数据目录。不同路径可以有相同 basename；名称有歧义时，查看 `db.snapshots`，再用
`db.snapshots[snap.key]` 按完整 key 选择。

数据库对象也能直接作为计算输入：

```python
res = cc.run(snap)                    # 先查结果，未命中才加载
```

对象的精确输入登记后，缓存命中不会调用粒子加载器，原粒子文件离线时也能读取
已存结果。`cc.run(sim, database=db)` 无法省掉调用者此前已经执行的加载。

## 保留精确的粒子选择

```python
with db.use():
    selected_result = cc.run(sim[[2, 0, 2]])

snap = db.snapshots['snapshot_099']
selected = next(iter(snap.selections))  # 本例仅有一个已登记选择
particles = selected.load()
assert len(particles) == 3
saved = selected.results[cc]
```

已存选择保留粒子顺序和重复索引。Pynbody 要求选择遵循根快照的 family-block
顺序；跨 family 交错会报错。重载会检查根粒子数和选择身份，但这些检查无法发现
任意保持粒子数不变的数据修改。

## 浏览 halo

本版本已验证的适配器支持 `HaloNumberCatalogue`，其整数数组给每个已加载粒子
指定一个 halo 编号。下面假定你的 `sim` 提供 `grp` 数组，且目录中有 ID 为 7 的 halo：

```python
from pynbody.halo.number_array import HaloNumberCatalogue

catalogue = HaloNumberCatalogue(sim, array='grp', ignore=-1)
res = cc.run(catalogue[7])
res.save(db, name='halo_mass')

snap = db.snapshots['snapshot_099']
halo = snap.halos[7]
halo.results['halo_mass']
halo.load()
cc.run(halo)                          # 命中已存结果时不加载粒子
```

保存前保留 catalogue 对象，让库能够捕获目录元数据。对于此适配器，保存一个活的
Halo 会自动登记目录，并根据粒子归属描述生成 revision。目录已失效或不受支持时，
库会给出提示，已存对象仍可通过 `snap.selections` 访问。

也可以自己命名并登记目录：

```python
cat = db.register_catalogue(snap, catalogue, name='groups', revision='v1')
halo = cat.halos[7]
```

`7` 是原目录 ID，不是行号。登记会复制已经加载的归属数组，并列出 ID，不逐个
加载 halo。存在多个目录或 revision 时，使用完整目录 key，或显式设定默认目录：
`db.set_default_catalogue(snap, cat.key)`。不同目录命名空间中的精确粒子选择，若
输入身份一致，可以共享计算缓存。

登记时分批写入 halo。若某行违反完整性约束，适配器会按目录顺序提交该行之前已接受的
halo，再抛出 `IntegrityError`。用相同的快照、目录名、版本和粒子归属
[重试](../tests/test_catalogue_transactions.py)，可以保留已有对象的 ID，继续登记剩余对象。
同一版本的粒子归属发生冲突时会抛出 `ValueError`。

`cat.subhalos` 和 `halo.subhalos` 展示已登记的 subhalo 元数据。重载 subhalo
需要显式保存的粒子选择绑定。整数数组适配器不会推断 host 或 subhalo 归属。
其他 halo finder 需要经过验证的适配器，库不会猜测其构造参数。

## 按需登记模拟名称、自定义加载器

默认快照身份使用绝对文件路径。需要明确的科学身份时，可以登记模拟、快照和
可选的数据 revision：

```python
def load_custom(path):
    loaded = pynbody.load(path)       # 在这里绑定格式专用参数
    loaded.physical_units()
    return loaded

snap = db.register(sim, simulation='simulation-A', snapshot='099',
                   revision='r1', loader='custom')
db.bind_loader('custom', load_custom)
res = cc.run(snap)
db.simulations['simulation-A'].snapshots['099']
```

之后使用返回的对象，或在 `db.use()` 内计算。逻辑登记不会改写先前按路径身份
保存的结果。同一路径有多个 revision 时，需要选择具体对象；原始 sim 输入会
报告歧义。重开数据库后重新绑定自定义 loader；读取缓存结果不要求 loader 绑定。
Database 不会恢复早先 `pynbody.load()` 的任意 kwargs，也不序列化加载器函数。

原地修改数组不会改变默认缓存 key。用 `refresh` 更新当前结果，或用新的数据
`revision` 区分输入版本。默认模式下移动路径会改变身份；显式逻辑身份支持位置
别名。Calculator 在同样参数下改变科学行为时，需要更新其声明的 signature
version。数据库不归档粒子文件。

持久保存要求稳定的文件输入和计算器身份。内存 `pynbody.new()`、部分加载的文件
根对象、有外部活动变换的对象不能静默作为完整文件写入缓存。部分加载默认文件时，
需要用独立的逻辑身份和显式自定义 loader 定义其重载方式；不能沿用完整文件的默认
身份。支持的变换应放进 Calculator DAG。SQLAlchemy 是可选存储依赖。已有数据库不会自动迁移。

元数据确认失败时保留异常中的回执和操作编号。排除故障且确认回执存在后，
调用 `db.recover(error.result_ref, operation_id=error.operation_id)`，只完成这次调用，
不追加载荷。只传固定回执的 `db.recover(ref)` 只处理原生产操作，不结束后续复用。
可以用 `db.fetch(ref)` 检查未确认的值。若 `publication_pending` 为真，需恢复后重新读取再保存。

用 `db.bind_alias(ref, name="mass")` 给已确认的输入和配方命名，不产生新版本。
名称跟随刷新后的当前值。要回读原版本请保留固定回执。重新保存取回的结果会创建新版本，
`db.describe(new_ref)["copied_from"]` 记录父版本以及是否复制成员与参考系证据。
只有同库且未改动的副本可以继承这些记录。低层 `store=` 和 `reuse=` 调用请与 Database 和 mode 参数分开使用。

完成当前 Notebook 的数据库操作后关闭连接：

```python
db.close()
```

脚本中可以使用 `with pe.Database(...) as db:` 管理生命周期，但需将依赖该数据库
的操作放在这个上下文内。

## 本地 SQLite 日志、检查点与备份

本地磁盘上频繁提交小事务时，可以显式启用预写日志（WAL）。切换模式前请关闭其他连接。
日志模式会保存在文件中，省略 `journal_mode` 时沿用已有模式。如需切回，显式指定
`journal_mode="delete"`。Database 为每个连接设置 `synchronous=FULL`。

```python
from pynbodyext import Database

with Database("analysis.sqlite", journal_mode="wal", wal_autocheckpoint=1000) as db:
    print(db.journal_mode, db.synchronous, db.wal_autocheckpoint, db.wal_size_bytes)
    progress = db.checkpoint()
    print(progress.busy, progress.log_frames, progress.checkpointed_frames)
    snapshot = db.backup("analysis-backup.sqlite")
```

WAL 允许写入者提交时读者继续使用原快照，同一时刻仍只有一个写入者。请仅在同一台机器的
本地文件系统上使用，避免网络共享目录。并发写入和执行检查点前，建议使用 SQLite 3.51.3
及以上版本，或包含 [WAL 重置修复](https://www.sqlite.org/wal.html#walreset) 的构建，
例如 3.50.7 和 3.44.6。用可能受影响的版本以可写方式打开 WAL 库时，Database 会给出警告。

`wal_autocheckpoint` 按页数设置每个连接的自动检查点阈值。省略时保留 SQLite 默认值，
设为零会关闭这些连接的自动检查点。`checkpoint()` 默认使用被动模式。长时间读取时，即使
`busy` 为零，也可能还有未写回的帧，请对比返回的两个帧数。完成写回后，WAL 文件可能仍
保留可复用空间。`checkpoint("full")`、`"restart"` 和 `"truncate"` 可能等待锁释放。
成功的 truncate 会把 WAL 文件缩到零。执行检查点需要可写的 WAL 数据库。

两种模式均可使用 `backup(destination)` 在线备份。只复制主文件可能遗漏 WAL 中已提交的数据。
方法返回备份的绝对路径，副本采用 DELETE 模式，可独立打开，保留 UUID 和已保存结果。
外部粒子文件仍在原位置。请在已有目录中使用新文件名，目标旁不能有同名的 SQLite 辅助文件。
持续遇到锁冲突达五秒时抛出 `TimeoutError`，不会发布未完成的副本。
POSIX 目录需要支持硬链接。只读源库允许查询和备份，打开时请省略日志选项。
SQLite 仍可能需要访问 WAL 和共享内存文件或具备创建它们的权限。

## 运行完整示例

在仓库根目录执行：

```bash
uv run --no-sync python examples/save_results.py
```

脚本创建并重载四粒子的 Tipsy 文件、检查单位、保存并刷新结果、重载精确选择与
halo，然后重开 SQLite 并绑定一个必定报错的加载器。最后的命中断言证明根快照、
选择和 halo 结果都能在不加载粒子的情况下复用。脚本打印临时输出目录，并保留
文件供检查。

## 执行固定样本研究

```python
from pynbodyext import Database, StudyTable
from pynbodyext.properties import ParamSum

with Database("analysis.sqlite") as db:
    snapshot = db.snapshots["snapshot_099"]
    sample = db.study(objects=[snapshot], calculations={"mass": ParamSum("mass")})
    sample.save(name="sample-v1")
    plan = sample.plan()
    attempt = sample.run(errors="collect")
    failed = attempt.cells(status="failed")
    attempt.save("sample-attempt.json")

frozen = StudyTable.load("sample-attempt.json")
row = frozen[frozen.objects[0]]
if row.cell("mass").status == "succeeded":
    print(row["mass"])

with Database("analysis.sqlite", read_only=True) as db:
    current = db.studies["sample-v1"].collect(missing="keep")
```

`run()` 记录本次执行，`collect()` 固定当前缓存版本，后者无需加载器或
Calculator 绑定。auto 模式与单对象运行复用相同的结果版本。重试失败的
refresh 时指定 `mode="refresh"`，用 `cells=failed` 精确选择失败格。

从所属数据库重开 Study 定义。缓存未命中时，计算需要已登记的 Calculator
实现，也可通过 `bind_calculators` 绑定签名精确相符的实例。Study 在使用签名前
核对参与签名的构造参数当前值，包括构造函数规范化后的值。重开数据库后需
重新绑定自定义粒子加载器。表文件内嵌值和单位，可仅用 `StudyTable.load`
重开。成功格的 `cell.ref.record_ref` 是底层固定版本回执。向 `db.fetch`
传入 `cell.ref` 时，数据库同时核对命名空间和精确版本。

失败格保存诊断。未确认完成的格可单独保存 `recovery_ref`。用 `db.recover`
完成可恢复的保存，再调用 `collect` 观察缓存。可移植表拒绝不透明值，
覆盖文件需显式指定 `overwrite=True`。参见 [ADR-021](adr/0021-database-studies-and-detached-tables.md)。

## 从一次测量找回用过的粒子

计算成功保存后，可以从其输入对象找到实际消费过的 Filter 视图。重新打开数据库，仍可按原顺序取回包括重复索引在内的粒子。以下示例从已知精确成员的子晕开始。导入自己的目录时，可用 `host.subhalos.register(7, particles=view)` 将快照视图绑定到目录原始编号。省略 `particles` 就只登记目录对象，成员状态为未知。

```python
from pynbodyext import Database
from pynbodyext.filters import Disc, FamilyFilter
from pynbodyext.properties import AngMomVec, KappaRot
from pynbodyext.transforms import AlignVec

db = Database("analysis.sqlite")
snap = db.snapshots["snapshot_099"]
host = snap.catalogues["groups"].halos[42]
sub = host.subhalos[7]
stars = sub.members.register("star")
face_on = AlignVec(AngMomVec())
disc = Disc("10 kpc", "1 kpc")
calc = KappaRot().transform(face_on).filter(disc)
result = calc.run(stars)

disk = stars.members[disc]
particles = disk.load()
origin = stars.members.where(filter=Disc, transform=face_on).one()
face_on_particles = origin.load(frame="selection")
measurements = disk.used_by
```

`members[selector]` 读取已登记成员。`"star"`、`"dm"` 分别是对应 `FamilyFilter` 的简写。已确认的空选集粒子数为零，缺少登记时抛出 `KeyError`。多个来源筛出完全相同的索引序列时，`.load()` 可以直接取粒子，`.origins` 列出各次来源。如果索引序列不同，则用 `.where(...).one()` 指定来源。

`frame="selection"` 在独立视图上按记录的顺序重放旋转、位置平移和速度平移。周期回卷或未报告的自定义变换可能使坐标证据不完整，仍可用默认 `.load()` 取快照原坐标中的粒子。两种加载都依赖当时的快照版本仍可访问。

## 查找输出并连接子晕和宿主

`results.where` 返回已存输出的元数据。`filter=` 传类时按类型查询，传实例时按完整签名匹配。`transform=` 匹配声明的有序变换链，`uses=` 也查找测量定轴方向等依赖中的用途，`context=` 匹配实际见证的坐标。一次查询中的多个条件须命中同一个输出。

```python
hits = stars.results.where(transform=face_on, filter=Disc)
hit = hits.one()
value = db.fetch(hit.ref).value
uses = hit.members.where(role="output_filter", filter=disc)
original_particles = uses.one().load()
```

独立结果的输出路径为 `()`，具名 Pipeline 每个叶子占一行，例如 `("kinematics", "krot")`。这些输出共用根结果的固定版本引用。刷新后要重画旧图，可把 Study 单元格的 `ref` 和所需的 `output` 路径传给 `db.results.where`。

缺少成员观测记录时，`hit.members.recorded == False`。如果已确认结果的配方索引缺失
某个声明的输出，`db.results.where` 会抛出 `ValueError`。只要载荷完好，仍可用
`db.fetch(ref)` 直接[读取固定版本的结果](../tests/test_database_result_queries.py)。

完整样本要从目录清单出发做左连接，才能保住缺测子晕。对象与宿主定位键都包含数据库、快照、目录版本和保留类型的原始编号。`to_dataframe(limit=100, offset=0)` 按稳定的目录行顺序分页。元数据查询无需加载粒子。

```python
from pynbodyext.properties import ParamSum

cat = snap.catalogues["groups"]
mass = ParamSum("mass")
sub_measure = mass.filter(FamilyFilter("star"))
inventory = cat.subhalos.to_dataframe()
child = db.results.where(objects=cat.subhalos, calculator=sub_measure).to_dataframe()
hosts = db.results.where(objects=cat.halos, calculator=mass).to_dataframe()
comparison = inventory.merge(
    child[["object_locator", "ref"]], on="object_locator", how="left", validate="one_to_one"
)
host_mass = hosts[["object_locator", "ref"]].rename(
    columns={"object_locator": "host_locator", "ref": "host_mass_ref"}
)
comparison = comparison.merge(host_mass, on="host_locator", how="left", validate="many_to_one")
```

成功测得零质量仍有结果引用，缺测格的引用为空。`membership_known` 独立描述目录是否有精确成员信息。关库后，已导出的 Study 表仍可独立打开并读取当时的数值。

宿主与子晕的测量需要取自同一读时刻时，将它们的精确句柄和两个计算一起放入同一个 Study，调用 `collect(missing="keep")`。其他连接随后刷新数据库时，已成功的格子仍指向各自的固定版本。

## 比较同一快照的粒子集合

沿用上文已登记的子晕和宿主，直接比较保存的成员索引，无需加载粒子。

```python
overlap = sub.overlap(host)
print(overlap.intersection_count, overlap.left_fraction, overlap.right_fraction)
print(overlap.is_subset, overlap.same_sequence)
db.close()
```

两个占比分别以子晕和宿主的去重粒子数为分母，分母为零时返回 `None`。只有 `same_sequence` 同时考虑顺序与重复。两端必须来自同一个打开的数据库、同一个根快照版本。成员未知时无法比较。宿主关系本身不能证明粒子包含关系。

## 用 SubLink 追溯星系

提供目标所在的单个 HDF5 文件，或 `illustris_python.sublink.loadTree` 返回的列映射。下例从快照 99 的 SubfindID 7 开始，请按实际目标选择文件和编号。

```python
from pynbodyext.sublink import SubLinkTree

path = "tree_extended.0.hdf5"
key = (99, 7)
tree = SubLinkTree.read(path, root=key)
print([node.key for node in tree.main_branch(key)])
for descendant in tree.mergers(key):
    print(descendant.key, [p.key for p in tree.progenitors(descendant.key)])
```

主分支包含起点，沿 `FirstProgenitorID` 向前追溯，允许跨越快照。这里的并合节点指主分支上有多个直接前驱的后代，未加质量比限制。`tree.ancestors(key)` 遍历所有早期分支。`tree.descendant(key)` 在真实终点返回 `None`。已知指针指向裁剪范围外时，沿该指针查询会抛出 `KeyError`。统计并合次数应使用完整子树，只下载主分支可能缺少次前驱。

需要留存时，导入一次即可。已有目录时，可把各快照对应的确切目录版本绑定到树上。下例假定早期子晕已存有一条总质量结果。

```python
from pynbodyext.properties import ParamSum

with pe.Database("analysis.sqlite") as db:
    cats = {s: db.snapshots[str(s)].catalogues["groups"] for s in (99, 97)}
    db.import_sublink(path, name="galaxy", revision="v1", root=key, catalogues=cats)

with pe.Database("analysis.sqlite", read_only=True) as db:
    tree = db.tree("galaxy", revision="v1")
    previous = tree.object((97, 8))
    print(tree.locate(previous).key)
    hit = previous.results.where(calculator=ParamSum("mass").signature_key).one()
    print(db.fetch(hit.ref).value)
```

`tree.root_key` 保存导入时指定的坐标，未裁剪时为 `None`。只研究拓扑时可省略 `catalogues`。查询未绑定快照或未登记的子晕会抛出 `KeyError`。重开数据库后无需访问 HDF5 或粒子文件即可追溯。树内指针使用 `SubhaloID`，目录中的整数编号应对应当时快照的 `SubfindID`。

大文件建议指定 `root`。有 `LastProgenitorID` 时，先分块扫描两列编号，再切片读取目标子树。缺少该列时，会先为给定的全部拓扑建立索引，再选出祖先。重开时选中版本的节点会驻留内存。树表不复制粒子数组或目录物理量。详见 [ADR-026](adr/0026-particle-overlap-and-sublink.md)。

## 沿主分支批量测量

在完整开发环境的仓库根目录执行 `uv run --no-sync python examples/follow_branch.py`，即可体验自建数据的完整示例。下例沿用上一节已导入的树。导入时明确选过根节点便可省略 `root`，导入整份文件时需要指定起点。

```python
import pynbodyext as pe
from pynbodyext.properties import ParamSum

with pe.Database("analysis.sqlite") as db:
    tree = db.tree("galaxy", revision="v1")
    study = tree.study(root=(99, 7), calculations={"M": ParamSum("mass")})
    study.save(name="mass-history")
    table = study.run(errors="collect")
    table.save("mass-history.json")

history = pe.StudyTable.load("mass-history.json").timeline
print(history.snap_nums, history.subfind_ids)
print(history.column("M", units="Msol"))
print(history.cell((97, 8), "M").status)
```

时间轴从起点沿 SubLink 向早期排列。快照号表示编号，转换为物理时间还需模拟的时间或红移元数据。每个实际节点保留一个位置，缺少目录也会占位。普通 Study 表和 `plan()` 只包含有精确输入的对象。

| 节点情况 | `timeline.cell(key, "M")` 的含义 |
| --- | --- |
| 该快照未绑定目录 | `missing`，原因为 `unbound_catalogue` |
| 目录中没有该整数编号的子晕 | `missing`，原因为 `unregistered_subhalo` |
| 子晕已登记、粒子成员未知 | `missing`，原因为 `unknown_membership` |
| 被表格筛选条件排除 | `missing`，原因为 `filtered_out` |
| 有精确输入 | 原 Study 单元格，保留状态、固定结果引用和错误信息 |

`timeline.column` 掩盖缺口和未成功的测量，实测零值仍为零。只看已有测量可调用 `study.collect(missing="keep")`，不会触发计算。在打开的库中用 `db.studies["mass-history"]` 取回当初固定的覆盖范围。补录新对象后重新调用 `tree.study`，用新名称保存扩展后的定义。普通研究的 `timeline` 为 `None`。

## 按红移比较两条时间轴

读取两份已导出的主分支表，分别提供各自模拟的快照号到红移的映射。缺测节点也需要红移。
下例的红移仅作示范，实际使用时请换成两次模拟的元数据。

```python
from pynbodyext import StudyTable

a = StudyTable.load("history-A.json")
b = StudyTable.load("history-B.json")
paired = a.align_redshift(
    b, redshifts={99: 0, 98: 0.04, 96: 0.5},
    other_redshifts={80: 0, 77: 0.2, 75: 0.4}, max_delta_z=0.05,
)
mass_a, mass_b = paired.columns("M", units="Msol")
for match, (left, right) in zip(paired.matches, paired.cells("M"), strict=True):
    print(match.left, match.right, match.left_z, match.right_z, match.delta_z, right.reason)
```

结果按原顺序保留 A 的全部节点。99 和 98 都匹配到 B 的 80。96 的最近候选为 75，
`delta_z = right_z - left_z = -0.1`，偏差绝对值超限，因此 `matched` 为假。
右侧单元格的原因为 `outside_tolerance`，对应列值被掩盖，仍可查看候选坐标。
省略容差时接受所有最近匹配，传零时只接受红移相等的匹配。

红移必须有限且大于 −1。仅在已记录的节点中查找，距离相等时取 B 时间轴中靠前的节点。
缺少测量值时仍按坐标匹配。匹配成功后，两边分别保留原表的状态、错误和固定结果引用。
列名不同时可以使用 `paired.columns("M", "mass", units="Msol")`，请确认两列物理含义可比。

### 绘制并合树

```python
from pynbodyext.plot.merger_tree import layout_merger_tree, plot_merger_tree

layout = layout_merger_tree(tree, root=(99, 7))
ax = plot_merger_tree(tree, root=(99, 7), labels=True)
ax.figure.savefig("mergers.png")
```

传入 SubLinkTree 或已入库的树。导入时已指定根节点的树可省略 `root`。
每个叶节点占一列，纵坐标为实际快照号，虚线表示连边跨过了快照。
启用标签时显示 SubfindID。所需前驱在截取范围以外时抛出 `KeyError`。
[可运行示例](../examples/compare_galaxies.py) 创建两棵树，并在关闭两个数据库后比较时间轴。

## 大目录分批计算

沿用打开的 `db` 和已登记子晕成员的目录 `cat`。每列可传计算器、完整签名或可读键。

```python
columns = {"M": ParamSum("mass").signature_key}
with db.particle_cache() as cache:
    for group in db.study_batches(objects=cat.subhalos, calculations=columns, batch_size=32, max_particles=500_000):
        page = group.run(errors="collect")
        print(page.column("M", units="Msol"))
    print(cache.hits, cache.misses)
```

直接传目录集合可按数据库主键分页，也可传入精确句柄或引用的迭代器。首次迭代固定计算列。每批为一个独立 Study，批内重复的精确输入会报错。跨批次不做全局去重，也没有跨页读快照。后来登记的对象可能出现在后续页。建议每批单独导出或用完后释放。普通目录中的未知成员需先登记或筛选样本，树的缺口策略只用于主分支。

省略 `max_particles` 时只按行数分批。设置正整数预算后，还会限制每批已登记的选区长度之和。
重复索引逐次计数，完整快照按全部粒子计数。单个超限对象独占一批。规划时保持输入顺序，
最多预读一个对象，只读取成员元数据。预算用于估计工作量，加载器仍可能分配完整快照的内存。

### 跨批次复用一个快照

对同一快照做串行分析时，可以把循环放进 `with db.particle_cache()`。数据库句柄的 `.load()`、计算器执行和 Study 单元格共用这个开关。省略这个代码块时，每次请求粒子仍会调用加载器。直接传入计算器的内存模拟对象不经过此缓存。

- `cache.hits` 统计根快照复用次数，`cache.misses` 统计加载器调用次数，含失败尝试。预检、收集和已有结果命中都不计数。所有结果都已存库时，两项可以同时为零。
- `mode="refresh"` 会重算结果，仍可复用粒子。若下次需要重新加载，请先调用 `cache.clear()`。计数继续累计。切换快照、版本、数据副本或绑定的加载器会替换缓存。模拟数据发生科学意义上的变化时，要登记新版本。
- 嵌套代码块各自保留一项。正常退出或异常退出时，缓存都会释放自己持有的引用。用户仍持有的视图可能继续引用母快照。请串行使用，期间保持输入文件和加载配置稳定。

每次计算首次访问某个字段时，pynbody 会创建独立工作副本。即使子晕很小，也可能复制**整个母快照的该字段**。批次大小限制一起保留的结果数量，快照本身的内存需求仍需单独估算。若自定义加载器依赖每次调用的副作用，或计算器依赖特定快照类的自定义方法，建议保持默认方式。[可运行示例](../examples/follow_branch.py) 用两个单对象批次检查实际加载次数。

### 读取 Gadget 快照中的粒子族专属字段

在混合快照上，`ParamSum("u").filter(FamilyFilter("gas"))` 和 `snap.load().gas["u"]` 读取同一个气体字段。单独的粒子族筛选及明确限定一个粒子族的交集都会保留原生字段读取方式。交集的两个条件仍在原父视图上求值。普通掩码、取反和并集不推断粒子族。是否启用粒子缓存不影响这些规则。

族视图读取当前内存中的快照。在混合 Gadget 快照上，先取 `sim["rho"]` 可能生成全体粒子的 SPH 密度，遮住已存的气体密度。此时连 `sim.gas["rho"]` 都会读到全局推导值。如果根快照同时持有全局数组和同名的族数组，用 `FamilyFilter` 读取该字段会抛出 `ValueError`，本次计算结果不会入库。其他字段仍可读取。自定义加载器应返回未发生冲突的根快照。启用粒子缓存时也会检查副本的来源。比较两者时，请对同一数据库对象分别执行两次 `run`，各用 `mode="manual"`。即使在 `db.particle_cache()` 中，两次计算也有独立的工作视图。避免在同一个已加载快照或同一条 Pipeline 中混用这两种读取方式。确认结果后，对单独的气体计算使用 `mode="refresh"` 保存新版本。

[FamilyFilter 版本 1](adr/0030-filter-family-views.md) 会改变包含它的配方签名。请使用新配方重算受影响的结果。`db.fetch(ref)` 会读回旧回执中保存的值，重建计算器描述时可能提示版本变化。`CalculatorBase.from_key(old_key)` 遇到版本不匹配会报错，重新执行时请构造当前版本的配方。已保存的别名和 Study 名称保留旧绑定，请为更新后的定义使用新名称。比较历史气体密度之前，先与 Gadget 文件中的原始字段核对。
