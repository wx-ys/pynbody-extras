# 从恒星形成时刻到盘风和投影测量

[English](formation_and_feedback.md) · [气体、投影和演化史](gas_and_histories.zh-CN.md)

## 每形成一个太阳质量的恒星，会流出多少气体？

前两个例子可以在同一 Python 会话中依次运行。示例星系盘位于 xy 平面，中心在原点，系统速度为零。
处理周期快照时，先处理周期边界并选择参考系。将共用的变换施加在外层 Pipeline 上，
便能在完成各项测量后恢复原参考系。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import (
    MassLoading, PlanarTransport, StarFormationHistory,
    StarFormationLaw, StarFormationRate,
)

sim = pynbody.new(gas=2, star=2)
sim.properties["time"] = SimArray(1.0, "Gyr")
sim["pos"].units = "kpc"
sim["vel"].units = "kpc Gyr^-1"
sim["mass"].units = "Msol"
gas, stars = sim.gas, sim.star
gas["pos"][:] = [[-1, 0, 1], [1, 0, -1]]
gas["vz"][:] = [3, -4]
gas["mass"][:] = [2e7, 1e7]
gas["metals"] = SimArray([0.01, 0.02], "1")
stars["pos"][:] = [[-1, 0, 0], [1, 0, 0]]
stars["vz"][:] = [2, -2]
stars["mass"][:] = [8e6, 9e6]
stars["birth_mass"] = SimArray([1e7, 1e7], "Msol")
stars["tform"] = SimArray([0.3, 0.95], "Gyr")

grid = Bin1D("x", edges=[-2, 0, 2]) @ Bin1D("y", edges=[-1, 1])
recent = StarFormationRate("100 Myr", mass_field="birth_mass")
wind = PlanarTransport(
    [0.5, 1.5], direction="outflow", metal_fraction_field="metals",
).filter(FamilyFilter("gas"))
budget = Pipeline({"outflow": wind, "sfr": recent})
analysis = Pipeline({
    "history": StarFormationHistory([0, 0.7, 1], mass_field="birth_mass"),
    "law": StarFormationLaw(grid, mass_field="birth_mass"),
    "loading": MassLoading(source=budget),
})
results = analysis(sim)
np.testing.assert_allclose(results["law"]["sfr"].sum(), 0.1)
np.testing.assert_allclose(results["loading"]["mass_loading"], [[1]])
np.testing.assert_allclose(results["loading"]["outflow_metallicity"], [[0.014]])
```

过去 100 Myr 内有一颗恒星粒子形成。按初始质量计算，平均恒星形成率为 0.1 M☉/yr。
盘面上、下两侧的流出率分别为 0.06 和 0.04 M☉/yr，合计质量负载因子为 1。
`metal_loading` 是金属流出率除以恒星形成率，`outflow_metallicity` 是金属流出率除以气体流出率。
两者的分母不同，本例中数值恰好相等。

- `StarFormationRate` 与 `StarFormationHistory` 默认使用 `massform`。
  若快照的初始质量字段叫 `InitialMass`，需指定 `mass_field="InitialMass"`。
  要用当前存活质量加权时，显式选择 `"mass"`。负形成时间不参与计算。
  若缺少默认的 `tform`，按快照宇宙学对每个不同的正 `aform` 调用 pynbody 标量年龄计算。
  不同历元很多时会比插值耗时。直接提供物理形成时间可免去这一开销。
- 时间数值以 Gyr 为单位。观测时间由 `now` 或快照时间给出。时间箱包含最后一个右端点。
  `t10`、`t50` 和 `t90` 是时间箱范围内的累积形成质量首次达到相应比例的实际形成时刻。
  比较时沿用原始质量单位，汇总后再换算为太阳质量。同龄星的排列顺序不影响临界点判定。
  `burstiness` 是各箱 SFR 按箱宽加权的标准差除以加权均值。
- 近期窗口默认取 10、50、100、500 Myr，包含两端点，按各自完整时长计算，独立于历史分箱范围。
  标量形成率设置 `specific=True` 时，除以当前恒星质量得到比恒星形成率。
  为形成史传入以 kpc 表示的 `radial_edges` 可按当前柱半径分环。
  当前成员包括吸积来的恒星，仅靠当前位置无法推断出生半径或形成时的宿主。
- `StarFormationLaw` 对气体和恒星使用同一组环带（`Bin1D("rxy", ...)`）或像素，
  输出气体面密度、SFR 面密度和气体耗尽时间。用 `gas_sfr_field` 可另外取得气体瞬时估计。
- 薄层按 |z| 分组，包含内边界、排除外边界，恰好在中平面的粒子不参与计算。
  向外速度为 sign(z) × vz。需要有限盘半径时先应用盘筛选。
  通量数组按高度区间和温度相排列。后缀 `_by_side` 表示最后一维依次为下侧、上侧。
  质量负载的输入可以是平面或球壳输运，必须指定 `direction="outflow"`。
  零分母对应的比值未定义。计算不推断盘风的传播时延。
- 有向净流请读取直接合计。上下两侧或流入流出先各自舍入再相加，可能丢失微小余量。
  示踪质量可单独输运。若同时输出金属输运，母体质量必须逐粒子与总质量一致。
- `MassLoading` 相除前把各个质量率统一至 Msol/yr，结果中的外流数组与上游相互独立。
  受影响的配方版本见 [ADR-100](adr/0100-formation-and-wind-budgets.md)。

## 投影中的不同成分各占多少？

```python
from pynbodyext.properties import (
    ColumnDensity, CoveringFraction, ProjectedKinematics,
    SpectroscopicTemperature, combine_kinematics,
)

motion = ProjectedKinematics(grid, apertures=["2 kpc"])(stars)
np.testing.assert_allclose(motion["apertures"]["lambda_r"], [1])
pooled = combine_kinematics(motion, bin_num=np.array([[0, 0]]))
np.testing.assert_allclose(pooled["weight"].sum(), motion["weight"].sum())

gas["temp"] = SimArray([1e7, 2e7], "K")
gas["rho"] = SimArray([2e7, 1e7], "Msol kpc^-3")
gas["ne"] = SimArray([1e-3, 2e-3], "cm^-3")
gas["nH"] = SimArray([1e-3, 1e-3], "cm^-3")
gas["band"] = SimArray([1e-23, 2e-23], "erg cm^3 s^-1")
columns = ColumnDensity(grid, "nH")
cover = CoveringFraction("1e17 cm^-2", [0, 3], source=columns)
hot = SpectroscopicTemperature(
    grid, min_temperature="1e7 K", xray_coefficient_field="band",
)
maps = Pipeline({"cover": cover, "hot": hot})(gas)
np.testing.assert_allclose(maps["cover"]["covering_fraction"], [1])
np.testing.assert_allclose(maps["hot"]["spectroscopic_temperature"], [[1e7], [2e7]])
```

**运动学**使用分箱顺序 (nx, ny)，剩余的坐标轴为视线方向。显式扣除系统速度或先变换参考系。
在恒星选区上设 `band="V"` 可将 `V_mag` 换成相对光度，也可用 `weight_field` 指定线性权重。
恒星种群模型取决于所选星等字段。比较多个视角时，可在 Pipeline 各输出上分别应用 `AlignVec`。

累计椭圆孔径由半长轴（kpc）、轴比 `axis_ratio` 和从第一坐标轴向第二轴量取的角度 `pa_deg` 确定，
用像素中心判定是否纳入。以像素权重 F 和圆投影半径 R 计算
λ_R = Σ FR|V| / Σ FR√(V²+σ²)，V/σ = √(Σ FV² / Σ Fσ²)。
光度轴取通量加权的中心空间二阶矩中较大特征值对应的方向。
只有两个特征值之差**严格大于**其和的 10⁻¹² 倍时，光度轴才有定义。
否则光度位置角与失配角均记为 NaN。运动学轴由加权线性速度梯度独立确定。
简并位置角与无定义比值记为 NaN。

用 [Kinemetry](kinemetry.zh-CN.md) 逐半径测量退行侧方向、轴比和奇数阶速度谐波。
`ProjectedKinematics(grid).image().kinemetry(radii)` 将投影和径向拟合绑定为同一个可回放配方。

`combine_kinematics` 接受均匀网格上的 PSF、分区标签或两者，输入使用图像顺序 (ny, nx)。
它先合并权重和速度矩，再求弥散。PSF 卷积采用边界补零，部分通量可能落到图像外。
标签为 −1 的像素不参与分区。

**柱密度**按粒子数密度乘以 m/ρ 再除以物理像素面积计算。另一种输入方式是指定元素质量分数与原子质量，
例如 `ColumnDensity(grid, element_field="O", atomic_mass="16 m_p", ion_fraction_field="O6_fraction")`。
离子比例以对应的母元素为分母。计算离子柱密度时，可直接把 `model.field("nOVI")` 作为数密度字段，
也可把 `model.field("fOVI")` 作为离子比例并提供氧质量分数。在[上游模型](thermochemistry.zh-CN.md)中选择电离背景。
可用 `temperature_cuts` 按温度相分别积分。视线深度需提前筛选。

覆盖率按柱密度达到或超过阈值的物理面积计算。按像素中心把整格划入半开环带，半径单位为 kpc。
有观测掩码时使用 `covering_fraction(result, threshold, edges, mask=observed)`，掩码按分箱顺序排列。
已观测的零柱密度像素计入分母。用 `pa_deg` 和 `half_angle_deg` 可以指定一对相反的扇区。

**热气体**可比较质量、发射量、可选能段光度加权的温度和类光谱温度。
最后一种权重为 nₑ² (m/ρ) (kT 以 keV 表示)^(−3/4)。
请按适用热气体范围选择 `min_temperature`（含）和可选的 `max_temperature`（不含）。
类光谱温度是代理量，未做光谱拟合或仪器响应模拟。
提供能段字段时，速度和弥散按光度加权，否则按发射量加权。
若需球壳剖面，省略网格，传入 `radial_edges` 和可选的 `temperature_cuts`。
球壳的速度默认沿 z 轴，可用 `los_axis` 指定。

## 并合前后何时出现恒星形成变化？

准备主分支 StudyTable `table`、与它匹配的 `tree` 和记录全部快照号到宇宙时间（Gyr）的映射
`times`。时间须递增。例中的 `M` 为标量质量，`sSFR` 为比恒星形成率，
例如可由 `StarFormationRate(specific=True, mass_field="InitialMass")` 测得。

```python
from pynbodyext.properties import event_windows, merger_changes, quenching_events, stack_events

mergers = merger_changes(table, tree, "M")
changes = quenching_events(
    table, "sSFR", "1e-11 yr^-1", times_gyr=times,
    min_duration_gyr=0.2, max_gap_gyr=0.4,
)
windows = event_windows(
    table, mergers, fields=["M", "sSFR"], times_gyr=times,
    offsets_gyr=[-0.3, 0.0, 0.3], tolerance_gyr=0.1,
)
if windows:
    stack = stack_events(windows, percentiles=[16, 50, 84], weight_by="galaxy")
    print(stack.values["M"], stack.galaxy_counts["M"])
```

用 `changes` 替换 `mergers` 可按持续淬火或复燃事件对齐，也可以传入 `spin_flips` 的结果，
只选取确认的翻转。持续时间达到要求后，事件锚点回溯到首次改变状态的输出。
缺测和超过允许长度的间隔会重置持续时间判定。

默认选择最接近目标时刻的记录，等距离时选较早者。单侧取样使用
`prefer="earlier"` 或 `"later"`。不插值或外推。
每个窗口的 `actual_offsets_gyr`、`reasons` 和 `refs` 保留实际偏移、缺测原因与回执。
同一快照命中多个偏移量时，仅用于其中最接近的一项。
将不同主分支的窗口拼接后即可叠加样本。每个偏移量上，同一分支的同一次输出只计一次。
`weight_by="galaxy"` 先按分支取中位数。`counts` 和 `galaxy_counts` 分别给出有效观测数和分支数。

比恒星形成率等于阈值时仍属活跃，包括单位换算后的等号。
同一输出重复出现时，须核对输入、计算、固定版本、有效性与物理值。
若同一计算有多个版本，从 `window.refs[field][i]` 取出希望采用的回执 `ref`，
给 `stack_events` 传入 `versions={(ref.database_id, ref.cache_key): ref.version_id}`。
缺少指定版本时报错。手工窗口中一致的无回执重复观测只计一次。
被时间匹配排除的候选不参与统计。
