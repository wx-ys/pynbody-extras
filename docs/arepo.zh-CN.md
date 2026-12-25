# 按区域读取宇宙学 AREPO 快照

[English](arepo.md) · [测量索引](../pynbodyext/properties/README.zh-CN.md) · [分块计算剖面](grids_and_lightcones.zh-CN.md)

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
- 六种类型依次为 `gas`、`dm`、`lowres`、`tracer`、原始类型 4 和 `bh`。整数 0 至 5 直接选择对应类型。对类型 4，`star` 选择 GFM_StellarFormationTime 为正的恒星，`wind` 选择非正的风粒子。示踪粒子只支持读取 TracerID 和 ParentID，不支持空间筛选。标识符保留原整数类型。

## 单位

采用 AREPO/TNG 宇宙学约定，Time 为尺度因子 a，HubbleParam 为 h。若 ComovingIntegrationOn 明确为零，读取器会拒绝输入。其他约定可用 [iter_hdf5_particles](../pynbodyext/extensions/properties/particle_chunks.py) 并显式声明原始单位。读取器使用头信息或参数中的 CGS 单位，沿用 AREPO 的换算常数，每 kpc 为 3.085678e21 cm，每太阳质量为 1.989e33 g。

| 存储列 | 物理输出 | 代码单位换算后的因子 |
| --- | --- | --- |
| Coordinates、CenterOfMass | kpc | a/h |
| Masses、HighResGasMass、GFM_InitialMass | Msol | 1/h |
| Density | Msol/kpc³ | h²/a³ |
| Velocities | km/s | √a |
| InternalEnergy | km²/s² | 1 |
| StarFormationRate | Msol/yr | 已为物理单位 |

对有质量的粒子族，若没有 Masses 列且 MassTable 对应项为正，使用常量质量。两个质量来源冲突时会报错。形成时刻、丰度、GFM_Metallicity、GFM_Metals 与 Machnumber 均无量纲。附加字段需声明原始单位，例如快照实际存有开尔文温度时可传 `field_units={"Temperature": "K"}`。需要时写明 a 和 h 的幂次。适配器不推导温度、不推断晕的身份，也不指定冷却率约定。
