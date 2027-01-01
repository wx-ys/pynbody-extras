# 气体输运、角动量与自束缚能

[English](galaxy_diagnostics.md) · [物理量测量](../pynbodyext/properties/README.zh-CN.md)

## 在同一参考系中比较恒星、气体和暗物质

先取星系选区 `sim`，处理周期边界、选择中心并扣除系统速度。以下示例使用气体温度
`temp` 和范围为 0 到 1 的金属**质量分数** `Z`。请按实际字段名调整。恒星总角动量
须非零。能量测量需要已编译的引力扩展。

```python
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import AngMomVec, RadialTransport, SelfBinding, SpinProfile

gas = FamilyFilter("gas")
stars = AngMomVec().filter(FamilyFilter("star"))
shells = Bin1D("r", vmin="0 kpc", vmax="30 kpc", nbins=3, include_rightmost=False)
transport = RadialTransport(
    ["0 kpc", "10 kpc", "20 kpc", "30 kpc"],
    temperature_cuts=["1e5 K"],
    metal_fraction_field="Z",
).filter(gas)
measure = Pipeline({
    "transport": transport,
    "gas_spin": SpinProfile(stars, component=gas, bins=shells),
    "halo_spin": SpinProfile(stars, component=FamilyFilter("dm")),
    "energy": SelfBinding(softening="100 pc"),
})
values = measure(sim)
hot_net = values["transport"]["mass_flux"][:, 1]
angles = values["gas_spin"]["angle_deg"]
retrograde = values["gas_spin"]["retrograde_fraction"]
bound = values["energy"]["is_bound"]
```

三个粒子族共用一套坐标与速度参考系。这里的参考方向来自选区内全部恒星。
若需要比较相同孔径内的组分，请对参考和目标使用一致的孔径。额外的参考系变换
应绑定到整个 Pipeline。[联合测量测试](../tests/test_galaxy_diagnostics.py)
还验证了参考系恢复、配方重建和缓存复用。

### 球壳上的分相输运

每个通量数组的一行对应一个球壳，一列对应一个温度区间。示例中第 0 列为
低于 10 万 K 的气体，第 1 列为大于或等于 10 万 K 的气体。可添加更多温度
切点，省略切点则只返回一列且不读取温度。空单元通量为零。结果同时保留以
kpc 和 K 表示的半径边界与温度切点。

厚度为 Δr 的球壳内，每个粒子的通量贡献为 q vᵣ / Δr。

| 输出 | q | 单位 |
| --- | --- | --- |
| `mass_flux` | m | Msol/yr |
| `metal_mass_flux` | mZ 或已有的粒子金属质量 | Msol/yr |
| `kinetic_energy_flux` | 当前参考系下的 ½m‖v‖² | erg/s |

设置 `direction="inflow"` 得到带负号的流入，`"outflow"` 得到带正号的流出，
`"net"` 是两者之和。`vmin` 作用于径向速率 |vᵣ|，包含阈值。球壳左闭右开，
排除径向方向未定义的原点。这些量估计单个快照的瞬时流率。

`metal_fraction_field` 和 `metal_mass_field` 二选一。都省略时不测量金属输运。
每个气体粒子的金属质量必须在零到该粒子总质量之间，分箱范围以外的粒子也要满足这一要求。
以太阳丰度为基准的金属丰度需先换成质量分数。温度、金属和热能字段需已存在
或可从快照直接读取。若需要借助物理模型推导，请先显式计算并保存到当前视图。

### 角动量偏离与逆行占比

`SpinProfile` 返回总角动量 L = Σm(r × v) 和比角动量 j = L / Σm。
`component` 只限制被测粒子，参考方向和分箱均在共同输入上计算。省略 `bins`
可得到整个组分的测量，使用 `rxy` 则按柱半径分环。显式数值边界采用当前半径
字段的单位。若需使用其他长度单位，建议给 `vmin` 和 `vmax` 传带单位的上下限。

逆行占比是满足 (r × v) · Lref < 0 的粒子质量占选中质量的比例。纯径向轨道计入
分母。总角动量抵消时夹角为 NaN，逆行占比仍可能有定义。总质量为零时比角动量
和逆行占比也为 NaN。可结合返回的粒子数、质量和角动量大小筛除方向不可靠的
测量。已有两个向量时可直接调用 `spin_angle_deg(first, second)`。

### 如何解读能量符号

`SelfBinding` 的范围是当前整个选区，与例子中的径向分箱相互独立。它只用选区
粒子求自势，排除粒子自身贡献，计算 W = ½ΣmΦself 与质心系动能 K。
指定 `thermal_field="u"` 后计入气体内能 U = Σm u，默认忽略。
`potential`、`kinetic`、`thermal` 和 `total` 均为单位 Msol km²/s² 的标量 SimArray。

`SelfBinding` 和 `IterativeUnbinding` 均可使用孤立 `method="fmm"`、
`"tree"` 或 `"direct"`。层级求解器可调 `leaf_capacity` 和
`multipole_order`。临界能量的符号与迭代后保留的粒子都应和直接求和对照。
周期势取零均值，不能用来定义孤立逃逸。见[粒子引力](../pynbodyext/gravity/README.zh-CN.md)。

`is_bound` 表示孤立选区整体满足 W + K + U < 0。此判据不能确定每个粒子是否
逃逸，也不能证明维里平衡。默认树算法使用 `theta=0.5`，临界情况在粒子数允许时
用 `method="direct"` 复核。按模拟设置选择软化长度和软化核（`"plummer"` 或
`"spline"`）。示例长度仅用于演示。软化长度为零时使用牛顿引力，正质量粒子不能重合。

在[一组 15,682 个粒子的对照](https://github.com/wx-ys/pynbody-extras/blob/b06fdefa70d54fbc06ac57bb515a834eb210f6c8/docs/work/FEAT-0034/handoff.md)中，取 100 pc 的 Plummer
软化长度，势能相对直接求和的差异在 `theta=0.5` 时为 0.20%，在 `theta=0.1` 时
为 0.0037%。这组数据的能量符号一致。实际差异取决于粒子分布和软化设置。

## 追踪相邻快照间的盘翻转

对已登记的主分支 `tree`，各帧须共用固定坐标轴。逐帧把盘旋转到正面会抹去
要测量的方向变化。下面用质心参考系测量各可用节点上的恒星角动量。

```python
from pynbodyext.properties import spin_flips
from pynbodyext.transforms import ShiftPosTo, ShiftVelTo

frame = ShiftPosTo("com").then(ShiftVelTo("com"))
disk = AngMomVec().filter(FamilyFilter("star")).transform(frame)
table = tree.study(calculations={"J": disk}).run(errors="collect")
changes = spin_flips(table, "J", threshold_deg=90, max_snapshot_gap=2)
for change in changes:
    if change.flipped:
        print(change.earlier, change.later, change.angle_deg)
```

`spin_flips` 也接受未分箱的 `SpinProfile` 列，支持离线读取已导出的 StudyTable。
区间按快照编号从小到大排列。夹角**严格大于**阈值才计为翻转。
`max_snapshot_gap` 限制快照编号差，与实际间隔时间无关。省略该参数时比较所有相邻
记录。遇到缺测、失败、被筛掉的节点或零向量、无效方向时，该区间返回
`flipped=None` 和原因，不会跨过该节点连线。可用两个端点的坐标调用
`table.timeline.cell(key, "J")` 检查原始测量。
