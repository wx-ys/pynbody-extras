# 快照读取与气体派生字段

[English](README.md) · [包导航](../README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md) · [AREPO 输入](../../docs/arepo.zh-CN.md)

常规格式使用 `pynbody.load(path)`。宇宙学 AREPO 快照如需校验单位、合并分片并按需加载字段，可选用 `load_arepo(path, take=...)`。两者均返回原生快照。已有快照或选区可以通过 `with_gas_fields(sim)` 获得按访问复制的独立快照，使用期间保持源数据不变。新建数据时可直接指定快照类。

```python
import pynbody
from pynbody.array import SimArray
from pynbodyext.snapshots import GasFieldSnap, with_gas_fields

s = pynbody.new(gas=2, star=1, class_=GasFieldSnap)
s["mass"] = SimArray([20., 40., 10.], "Msol")
s.gas["GFM_Metals"] = [[0.75, 0.25], [0.5, 0.5]]
s.gas["NeutralHydrogenAbundance"] = [0.5, 1.]
assert s.gas["mNeutral"].in_units("Msol").tolist() == [7.5, 20.]
fork = with_gas_fields(s)
fork.gas["mass"][0] *= 2
assert fork.gas["mNeutral"][0] == 15 and s.gas["mNeutral"][0] == 7.5
```

## 字段定义

混合快照用 `s.gas[name]`，纯气体根快照还可用 `s[name]`。筛选结果沿用父快照的气体缓存，保留选区顺序和重复行。表中单位对应调用持久转换 `physical_units()` 前的物理量。需要固定输出单位时用 `.in_units(...)`。

| 字段 | 输入与物理含义 |
| --- | --- |
| `mH`（Msol）、`nH`（cm⁻³） | `GFM_Metals[:, 0]` 给出氢质量分数。乘以 `mass` 得氢质量，乘以 `rho` 再除以质子质量得氢核数密度。 |
| `mNeutral`（Msol） | `mH` 乘 `NeutralHydrogenAbundance`，即氢中处于中性状态的总份额。 |
| `mHI`、`nHI` | `HIMassFraction` 是原子氢占气体的质量分数。乘以气体质量，或乘以气体密度再除以质子质量。 |
| `mH2`、`nH2` | `H2IMassFraction` 按气体质量计，包含两个氢核。计算分子数密度时除以两倍质子质量。 |
| `mHII`、`nHII` | 优先用气体质量分数 `HIIMassFraction`。缺少该列时，用 `mH` 或 `nH` 乘以 `1 - NeutralHydrogenAbundance`。 |
| `temp_ideal`（K） | 由存储的比内能 `u`、每氢核电子数 `ElectronAbundance` 和 GFM 氢质量分数求单原子气体等效温度。有效状态方程下的比内能可能包含额外贡献。 |

各物种质量统一用 Msol，数密度用 cm⁻³。单列计算只读取该列依赖。联合丰度守恒校验、其他列名、分子划分模型和热力学策略交给 [GasSpecies、HydrogenPartition 或 IonizationEquilibrium](../../docs/thermochemistry.zh-CN.md)。单凭 TNG 总中性氢丰度无法确定原子氢含量。`temp`、`rho` 等原生名称保留 pynbody 的定义。

## 作用域与修改

上表描述本地配方。其他包可以在 SimSnap 上为同名字段注册模型，例如 AnastrisTNG 可提供 `mHI`、`mH2` 和 `nH`。请先导入需要的读取器，再读取派生数组。用 `s.find_deriving_function("mHI")` 查看选中的配方，读取后用 `s.gas.is_derived_array("mHI")` 区分缓存的派生量与直接输入的列。在使用和重放期间保持注册环境一致。

- 仅在扩展类和相应的按需副本上注册。已存储的值优先，同名的原生配方或读取器配方也优先于扩展。气体派生列不能与其他粒子族的同名存储列合并。混合根快照不能用全局估算值覆盖气体密度。
- 缺少输入抛出 `KeyError`，单位、形状或分数非法会触发校验错误。已经缓存的 SPH 或热力学估计不能替代要求存储的输入，请显式提供物理量。
- pynbody 将派生数组缓存为只读。通过带名称的 SimArray 修改输入，再次索取派生量。在混合快照上用所属粒子族视图清除气体专属缓存，例如 `del s.gas["mH"]`。删除中间量也会使依赖它的结果失效。对裸 NumPy 视图写入、手工改单位标签或宇宙学属性都会绕过数组依赖追踪。切换参考系或时代应重新加载快照。
- 单靠路径无法重建字段和单位约定。[数据库重放](../../docs/arepo.zh-CN.md)需要绑定命名读取器。每种选择与约定使用不同的读取器 ID。
