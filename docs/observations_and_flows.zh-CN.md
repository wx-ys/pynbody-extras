# 投影观测量、流动和分箱统计

[English](observations_and_flows.md) · [气体物理输入](gas_dynamics.zh-CN.md) · [空间网格](fields_and_dynamics.zh-CN.md)

按顺序运行下面九段代码。人工构造的立方体每立方 kpc 有一个气体单元，左半区密度为右半区的三倍。场值、发射系数和仪器参数仅供演示，正式分析需要换成相应模拟和观测的标定值。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D, Pipeline

gas = pynbody.new(gas=64)
xyz = np.indices((4, 4, 4)).reshape(3, -1).T - 1.5
rho = np.where(xyz[:, 0] < 0, 3e6, 1e6)
gas["pos"] = SimArray(xyz, "kpc")
gas["mass"] = SimArray(rho.copy(), "Msol")
gas["rho"] = SimArray(rho, "Msol kpc^-3")
gas["vel"] = SimArray(np.tile([10., 0, 0], (64, 1)), "km s^-1")
gas["temp"] = SimArray(np.where(rho > 2e6, 2e6, 6e6), "K")
gas["smooth"] = SimArray(np.ones(64), "kpc")
gas["iord"] = np.arange(64, dtype=np.uint64)
x, y, z = [Bin1D(a, edges=[-2, -1, 0, 1, 2]) for a in "xyz"]
grid = x @ y @ z
mass = p.ParticleDeposit(grid, method="ngp")
speed = p.ParticleDeposit(grid, "vel", weight_field="mass", method="ngp")
temp = p.ParticleDeposit(grid, "temp", weight_field="mass", method="ngp")
```

## 1. 观测几何与 X 射线通量

观测几何和能带表须使用相同红移。近邻源可用 `observation_geometry(0, luminosity_distance="10 Mpc")` 配合零红移能带表。也可以单独给角径距离或以物理 kpc/角秒为单位的角尺度。宇宙学参数可传快照或字典，采用平直的物质与宇宙学常数模型，观测者红移为零。

```python
cosmo = {"h": 0.7, "omegaM0": 0.3, "omegaL0": 0.7}
geometry = p.observation_geometry(0.3, cosmology=cosmo)
species = p.GasSpecies(0.75, electron_abundance="xe")
gas["xe"] = np.ones(64)
table = p.xray_band_table([1e6, 1e7], [0.5, 4, 16],
                          [[1e-24, 2e-24], [3e-24, 4e-24]], redshift=0.3)
bands = p.XRayBands(table, bins=x @ y, electron_field=species.field("ne"),
                    hydrogen_field=species.field("nH"))
obs = p.XRayObservation(geometry, source=bands, aperture="1 kpc",
                         effective_area={"soft": "20 cm^2", "hard": "10 cm^2"},
                         exposure="1000 s")(gas)
soft = obs["bands"]["soft"]
flux = soft["energy_surface_brightness"] * obs["pixel_solid_angle"]
np.testing.assert_allclose(flux.sum(), soft["total_energy_flux"])
path = p.absorption_path(0, [0.3, 0.6], cosmology=cosmo, coverage=[0.8, 1.])
volume = p.survey_volume(0.1, 0.3, "1 deg^2", cosmology=cosmo)
```

能带表已选择相应的源静止系波段。能流为 L/(4π D_L²)，光子流为光子光度乘 (1+z)/(4π D_L²)。各像素根据自身物理面积和 D_A 换算角面积。圆形孔径按像素中心筛选，不向图外延伸。无量纲 Compton y 保持不变。

预期计数假定每个能带内有效面积恒定，需同时提供曝光时间。按需另用已有图像工具处理点扩散和噪声，示例未模拟能量重分布。`column_density_distribution` 可传 `path["delta_x"]` 或已有的 ΔX。覆盖率指已观测吸收程占比，存在红移缺口时分别计算有效区间再求和。视场体积为共动体积。

能带表和距离模型的红移需在换算为无量纲值后一致。例如，比例为 0.1 时，数值 1 表示 z = 0.1。观测结果单独保存投影边界和能带界限。

## 2. 单平面弱透镜

先选定中心、观测方向和视线深度。例中使用立方体内的所有粒子。分析完整模拟时应选齐相关质量组分。可给出以 Msol/kpc² 表示的物理临界面密度，也可从透镜和源的红移计算。

```python
crit = p.lensing_geometry(0.3, 1., cosmology=cosmo)["sigma_crit"]
plane = p.ParticleDeposit(x @ y, method="ngp")
lens = p.LensingMap(crit, source=plane)(gas)
profile = p.LensingProfile(Bin1D("rxy", edges=[1, 2, 3]), crit)(gas)
np.testing.assert_allclose(profile["enclosed_mass"][-1], gas["mass"].sum())
np.testing.assert_allclose((lens["kappa"] * crit * lens["cell_measure"]).sum(),
                           profile["enclosed_mass"][-1])
unknown = p.lensing_profile([1, 2], [1e7], crit)
assert not unknown["inner_known"] and np.isnan(unknown["delta_sigma"][0])
```

平直模型中，背景源的透镜到源角径距离为 (χ_s − χ_l)/(1+z_s)。前景或同红移源的效率为零。会聚图为 Σ/Σcrit，可先减去均匀背景。剖面在每个环的外边界计算圆内平均面密度，再扣除该环平均面密度，得到 ΔΣ。切向剪切为 ΔΣ/Σcrit。直接从粒子测量时包括首个边界以内的质量。离线环质量若从非零半径开始，需提供 `inner_mass` 才能计算包围量。均匀背景在 ΔΣ 中抵消。

透镜图保留测量时的像元面积与边界。之后修改原始投影不会改变上例的质量积分。即使是前景源，缺测像元的会聚仍为 NaN。若临界面密度为带单位的正无穷，也必须具备面密度量纲。缺测的临界面密度不能用来定义透镜。方法版本和重算建议见 [ADR-102](adr/0102-observation-inputs-and-geometry.zh-CN.md)。

## 3. 盘磁场和宇宙线分压

例中设置以微高斯为单位的纯环向场。对未标单位的数值用 `magnetic_unit` 指定单位，约定与 `MagneticDiagnostics` 相同。

```python
gas["B"] = np.column_stack((-xyz[:, 1], xyz[:, 0], np.zeros(64)))
gas["ecr"] = SimArray(np.full(64, 30.), "km^2 s^-2")
disc = p.DiscMagneticField([0, 0, 1], [0, 0, 0], radial_edges=[0, 1, 2, 3],
                           magnetic_unit="uG")(gas)
np.testing.assert_allclose(disc["toroidal_fraction"], 1)
cr = p.CosmicRayPressure("ecr", gamma=4/3)(gas)
np.testing.assert_allclose(cr["pressure"], cr["energy_density"] / 3)
```

环向正方向为盘法向叉乘径向单位矢量。螺距角为 atan2(B_R, B_φ) 对 π 取模，范围 [−π/2, π/2)。盘轴上仅 B_z 有定义。环向和极向能量占比在基底有效处对 B² 做体积加权。反转按相邻环带体积加权的 B_φ 均值异号判定，任一均值为零或缺测时不判反转。宇宙线比能为 u 时，分压为 (γ−1)ρu。磁压梯度未包含完整磁张力。

## 4. 速度流线与磁力线

沿静态场的单位方向用四阶 Runge–Kutta 法按弧长积分。提供分量按 xyz 排列的速度或磁场矢量，以及沿线采样的标量场。均匀速度场下，网格和 SPH 两条路线应一致。

```python
maps = Pipeline({"velocity": speed, "temp": temp})
line = p.Streamline([0, 0, 0], step=0.25, length=1., field="velocity",
                    fields=("temp",), source=maps)(gas)
np.testing.assert_allclose(line["position"][:, 0], line["arc_length"])
smoothed = p.SPHStreamline([0, 0, 0], step=0.25, length=1.,
                           fields=("temp",))(gas)
np.testing.assert_allclose(smoothed["position"], line["position"], atol=1e-12)
```

长度为每个方向的长度，单位 kpc。查看 `termination` 了解两侧的停步原因，用 `coverage` 检查矢量场支持情况，沿线标量见 `fields`。位置保留周期展开坐标，`crossings` 记录相对种子的有符号跨盒数。SPH 复用邻居索引，覆盖量为体积乘核函数的权重和。跨时刻演化请使用粒子轨迹。

## 5. 穿格射线、有限深度斜投影与辐射传递

`grid_ray` 按距离顺序穿过分片常量网格。单元索引按分箱轴排列，进出位置按 xyz 排列，积分使用实际穿格长度。下面沿 x 积分质量密度，再单独验证均匀发射平板。

```python
start, end = [-2, 0, 0], [2, 0, 0]
data = mass(gas)
ray = p.grid_ray(data, start, end, field="density")
np.testing.assert_allclose(ray["integral"].in_units("Msol kpc^-2"), 8e6)
view = p.off_axis_projection(data, [0, 0, 0], [1, 1, 0], width=2,
                             depth=2, resolution=(4, 4), field="density")
np.testing.assert_allclose(view["coverage"], 1)
slab = {**data, "emissivity": SimArray(np.full((4, 4, 4), 2.), "K kpc^-1"),
        "opacity": SimArray(np.ones((4, 4, 4)), "kpc^-1")}
transfer = p.ray_transfer(slab, start, end)
np.testing.assert_allclose(transfer["intensity"].in_units("K"), 2 * (1 - np.exp(-4)))
```

积分按长度加权。`weight_field` 额外影响均值和二阶中心矩。`peak_depth` 是首个达到最大值的片段中点到起点的距离。覆盖率为有效长度除以请求长度。斜投影的平行射线穿过像素中心，图按横轴、纵轴排列。有限厚度切片取均值。

多个沉积结果可放入按字段命名的流水线。各结果优先读取同名字段，缺少时使用 `values`。`GridRay` 和 `OffAxisProjection` 接收计算器作为来源。传递计算从起点到终点逐格求解 dI/ds = j − αI，不含散射。内部缺测时强度未知，网格外为空间真空。

## 6. 激波候选复核与耗散

有定义明确的模拟器标记时优先使用。这里另用解析的马赫数 3 激波检查跃变，法向从上游指向下游。密度、压力、温度、速度的裸数单位依次为 g/cm³、erg/cm³、K 和 km/s。

```python
up = {"rho": 1e-24, "pressure": 6e-15, "temp": 100., "vel": [3., 0, 0]}
down = {"rho": 3e-24, "pressure": 66e-15, "temp": 1100/3, "vel": [1., 0, 0]}
jump = p.shock_jumps(up, down, [1, 0, 0], frame="box")
assert jump["consistent"]
np.testing.assert_allclose(jump["mach"], 3)
gas["flag"] = (xyz[:, 0] == 0.5).astype(int)
gas["rate"] = SimArray(np.full(64, 2.), "erg s^-1")
flags = p.ShockDiagnostics("flag", frame="box", dissipation_field="rate",
                           dissipation_basis="power")(gas)
np.testing.assert_allclose(flags["total_power"], 32)
```

`flagged_count` 是气体单元数，一道激波可以覆盖多个单元。耗散按单位质量、单位体积或每个单元给出功率时，分别用 `specific`、`volume` 或 `power`。归一或时间单位未知时只统计标记。参考系标签记录当前速度参考系，不做变换。

`DirectionalShocks(source=candidates, frame="halo")` 根据相邻单元均值复核已有 `DirectionalCGM` 候选。`candidate`、`contact`、`consistent` 分别表示压缩跃变、可能的接触间断及与固定组成、局地平面、绝热理想气体模型的一致性。不能从中直接统计独立激波面数量。

## 7. 密度加权速度谱

默认扣除质量加权均速，均匀平移的贡献为零。第二个例子在网格上加入一个横波。计算假定物理空间均匀采样，盒子按周期延拓。

```python
products = Pipeline({"velocity": speed, "density": mass})
spectrum = p.DensityVelocitySpectrum(source=products, density_power=0.5,
                                     mean="mass")(gas)
np.testing.assert_allclose(spectrum["total_energy"], 0, atol=1e-18)
v = np.asarray(speed(gas)["values"]).copy()
v[..., 1] = np.sin(np.pi * np.arange(4)[:, None, None] / 2)
weighted = p.density_velocity_spectrum(v, data["density"], 4., density_power=1/3)
assert weighted["energy"].sum() > 0
```

变换的矢量为 ρᵖ(v−u)，用 `mean="mass"`、`"volume"` 或 `"none"` 选择质量均速、体积均速或零。p=1/2 时各壳之和测量单位体积动能。p=1/3 时是尺度统计量，单位为密度的三分之二次方乘速度平方。纵横分解作用于加权场。除体积均速外，真空单元可缺少速度。

各壳不含零模。扣均速后加权场仍可能有均值，因此单独报告 `zero_energy`。`total_energy` 默认包含零模，设置 `remove_zero=True` 可扣除。指定频率范围外的非零模单列为 `excluded_energy`，也计入总量。原有体积加权速度谱继续使用 `velocity_spectrum`。

## 8. 同址极值与条件分布

在释放粒子前，保存极值成员的 ID 和伴随字段。此例中，立方体高温一侧的气体在每个采样环带中均占质量的四分之一。

```python
radius = Bin1D("rxy", edges=[0, 1, 2, 3])
peaks = p.ParticleExtrema(radius, "rho", fields=("pos", "temp", "vel"))(gas)
assert peaks["valid"].all()
np.testing.assert_array_equal(peaks["id"], gas["iord"][peaks["index"]])
phase = radius @ Bin1D("temp", edges=[1e6, 3e6, 1e7])
hot = p.ConditionalDistribution("temp", field="mass.sum", threshold="3e6 K",
                                per_dex=True, source=phase)(gas)
np.testing.assert_allclose(hot["above_fraction"], 0.25)
weights = SimArray([1., 3.], "Msol")
moment = SimArray([10., 90.], "Msol km s^-1")
means = p.conditional_distribution(weights, 0, [0, 1, 3], numerator=moment)
np.testing.assert_allclose(means["forward_mean"], [10, 25])
```

`ParticleExtrema` 可接收分箱或 `ParticleClumps`。已有对齐数组和正整数标签时可用 `sample_at_extrema`，零标签为背景。并列时选输入顺序中首个达到有限极值的成员，伴随字段缺测时不替换成员。整数 ID 可以为零，使用前检查 `valid`。`index` 相对当前选区。

对加和量或计数按轴名或序号归一化。`fraction` 表示每格占比，`density` 表示每线性单位或每 dex 的密度。`forward` 和 `reverse` 均包括当前格。`above_fraction` 统计下界达到指定边界的各格。含成员的格子出现缺测时需先处理。空切片的占比无定义。求加权均值时传入分别加和的分子与分母，累加两者后再相除。
