# 读取宇宙学 AREPO 快照与区域

[English](arepo.md) · [测量索引](../pynbodyext/properties/README.zh-CN.md) · [分块计算剖面](grids_and_lightcones.zh-CN.md)

## 按需读取快照

常规文件和非共动 AGORA 快照使用 `pynbody.load`。遵循下述代码单位约定的宇宙学模拟可以选择 [load_arepo](../pynbodyext/snapshots/README.zh-CN.md)。它校验文件集合并扩展 [pynbody 原生 AREPO 读取器](https://pynbody.readthedocs.io/latest/reference/_autosummary/pynbody.snapshot.gadgethdf.html)。导入 pynbodyext 保持原来的读取器分派。

下例从带氢丰度列的 TNG 快照中选取前 10,000 个有质量的粒子。

```python
from pynbodyext.snapshots import load_arepo

s = load_arepo("output/snapdir_099", take=slice(0, 10000))
gas = s.gas
ids = gas["iord"]
positions = gas["pos"].in_units("kpc")
neutral = gas["mNeutral"].in_units("Msol")
```

省略 `take` 得到完整快照。切片或严格递增且不重复的数组按有质量粒子的顺序取行，索引从零开始，**不能填粒子 ID**。pynbody 负责字段映射，如 `Coordinates` 对应 `pos`，`Velocities` 对应 `vel`，`ParticleIDs` 对应 `iord`，`InternalEnergy` 对应 `u`，`Density` 对应 `rho`。默认暗物质族包含低分辨率物质，恒星族包含风粒子。用 `s.star[s.star["aform"] > 0]` 选已形成的恒星。没有 ParticleIDs 的类型 3 示踪粒子使用下方分块接口。

按需读取的数组在单位中保留 a 和 h。调用 `s.physical_units()` 可持续转换已读及后续加载的字段。pynbody 采用坐标数组的数据类型存储质量，包括常量质量。请求物种前请核对[气体字段输入表](../pynbodyext/snapshots/README.zh-CN.md)。[TNG 中性丰度](https://www.tng-project.org/data/docs/specifications/)给出总中性氢含量，原子氢需要显式分数或[划分模型](thermochemistry.zh-CN.md)。

如果所有粒子族都要用同一列，先从根快照取整列。例如先取 `s["iord"]` 再取 `s.gas["iord"]`，各视图即可共享同一数组。先分族加载再取整列，合并期间会同时保留分族数组和整列结果。只分析一个族时，直接读取该族即可。

`ParamSum("mass")` 保留输入单位。脱离快照的总量若仍有 h 因子，使用原快照提供的 `total.in_units("Msol", **s.conversion_context())` 换算。也可以在计算总量前调用 `s.physical_units()`。

混合根快照不能返回仅属于气体的字段。按此类字段设阈值时，先进入气体视图，如 `gas[gas["mNeutral"] > 0]`。计算器交集的两个条件均在同一输入上求值，条件本身需要气体字段时应在上层先限定气体。

## 限量分块读取物理列

先用三个物理坐标指定绝对中心 `center_kpc`，再选择只含一个快照的目录。也可传入单个 HDF5 文件或任一编号分片。下例累计物理半径 30 kpc 内的气体质量与恒星形成率。

```python
from pynbodyext.properties import inspect_arepo, iter_arepo_particles

path = "output/snapdir_198"
fields = ("Masses", "StarFormationRate", "ParticleIDs")
info = inspect_arepo(path, fields=(*fields, "Coordinates"))
print(info.counts, info.boxsize_kpc, info.units, info.scales)

gas_mass = sfr = 0.0
for part in iter_arepo_particles(
    path, family="gas", fields=fields, center=center_kpc, radius="30 kpc",
    periodic=True, chunk_size=16384,
):
    gas_mass += float(part["Masses"].in_units("Msol").sum(dtype=float))
    sfr += float(part["StarFormationRate"].in_units("Msol yr^-1").sum(dtype=float))
print(gas_mass, sfr)
```

`inspect_arepo` 按数字顺序核对分片，检查含高位字的计数、共同头信息、请求列的形状和单位，不读取粒子值。`info.counts` 给出各粒子类型的原始总数。迭代器输出第一块前会重复检查，并纳入筛选所需的隐式字段。读取期间请保持快照不变。

## 区域与粒子选择

- `radius` 选择开球，`width` 传一个或三个全宽，选择左闭右开的盒。裸长度以物理 kpc 计。默认使用立方周期盒中的最近镜像，传 `periodic=False` 可关闭环绕。输出位置仍为绝对物理坐标。
- 按粒子中心筛选。裁剪生成点可能改变 Voronoi 几何，也可能漏掉与区域相交的平滑核。做这类计算时需扩大输入范围。迭代器每块最多扫描 `chunk_size` 行坐标，只在命中块读取其他字段，保留原始行序。未命中的区域返回一个保留类型的空块。整个快照中缺少指定粒子族时会报错。
- 分块时用整数 0 至 5 选原始类型。名称 `gas`、`dm`、`lowres`、`star` 和 `bh` 分别表示类型 0、1、2、4 和 5。分块读取的 `dm` 只取类型 1，活动快照的 `s.dm` 可能包含多个类型。
- `family="star"` 和 `family=4` 都保留全部类型 4。采用 TNG 约定时，另加 `sample="formed_stars"` 选择形成因子为正的恒星，或用 `sample="wind"` 选择非正值。参与筛选的形成因子必须有限。检查结果中的总数始终按原始类型统计。
- 类型 3 有 ParticleIDs 时支持实体粒子字段和头部质量，有 TracerID 时只能读取 TracerID 与 ParentID，不能按空间筛选。`tracer` 只接受后一种布局。标识冲突或分片间解释不一致时，在输出前报错。标识符保留原整数类型。

## 单位

采用 AREPO/TNG 宇宙学约定，Time 为尺度因子 a，HubbleParam 为 h。若 ComovingIntegrationOn 明确为零，读取器会拒绝输入。其他约定可用 [iter_hdf5_particles](../pynbodyext/products/particle_chunks.py) 并显式声明原始单位。读取器使用头信息或参数中的 CGS 单位，沿用 AREPO 的换算常数，每 kpc 为 3.085678e21 cm，每太阳质量为 1.989e33 g。

| 存储列 | 物理输出 | 代码单位换算后的因子 |
| --- | --- | --- |
| Coordinates、CenterOfMass | kpc | a/h |
| Masses、HighResGasMass、GFM_InitialMass | Msol | 1/h |
| Density | Msol/kpc³ | h²/a³ |
| Velocities | km/s | √a |
| InternalEnergy | km²/s² | 1 |
| StarFormationRate | Msol/yr | 已为物理单位 |

两条读取路径均按 pynbody 的格式映射解析标准列，如 Mass/Masses、Velocity/Velocities 和恒星形成时刻。不同分片可以使用不同拼写。分块接口保留请求时的键名，拒绝来源冲突或用别名重复请求同一列。对有质量的粒子族，若质量数据集缺失且 MassTable 对应项为正，使用常量质量。

形成时刻、丰度、GFM_Metallicity、GFM_Metals、Machnumber 与[气体指南](../pynbodyext/snapshots/README.zh-CN.md)中的气体质量分数均无量纲。已存储的 Temperature 以 K 为单位，仍可显式指定一致的 `field_units={"Temperature": "K"}`。其他列请声明原始单位，需要时写明 a 和 h 的幂次。分块迭代器只返回请求的列。晕识别和冷却率约定由分析层处理。

## 重放

同一路径也可能由质量归一化或字段定义不同的原生读取器打开。扩展默认只使用会话身份。持久化结果时，请给完整读取器指定独立的逻辑名称，重新打开数据库进行新计算时再次绑定。

```python
from pynbodyext import Database
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParamSum

root = load_arepo("output/snapdir_099")
with Database("results.sqlite") as db:
    db.bind_loader("cosmo-arepo-v1", load_arepo)
    obj = db.register(root, simulation="zoom", snapshot="099", loader="cosmo-arepo-v1")
    result = ParamSum("mNeutral").filter(FamilyFilter("gas")).run(obj)
```

对部分加载，应绑定能复现相同 `take` 选择的具名读取器。名称说明读取方式，另用摘要记录实际读取的有序文件行。重载行不符会在计算前报错。文件内容变化时应指定新修订号。
