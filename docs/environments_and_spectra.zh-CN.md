# 从星系环境到谱线和气体结构

[English](environments_and_spectra.md) · [恒星形成与反馈](formation_and_feedback.zh-CN.md)

以下例子按顺序运行。小样本用于检查几何、数量级和守恒关系，各字段独立指定，不代表自洽的等离子体模型。真实星系应先选定成员、展开周期边界，统一中心、速度零点和朝向。需要气体专属字段的计算器使用 `sim.gas` 或 `FamilyFilter("gas")`。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.filters import Ellipsoid, FamilyFilter
from pynbodyext import properties as p

sim = pynbody.new(gas=4, star=2, dm=1)
sim.properties["time"] = SimArray(10., "Gyr")
sim["pos"].units = "kpc"
sim["vel"].units = "km s^-1"
sim["mass"].units = "Msol"
sim["mass"][:] = [1e5] * 4 + [2e5] * 2 + [4e6]
sim["phi"] = SimArray([0, 0, 0, 0, -1, -1, -2], "km^2 s^-2")
sim.star["x"][:] = [0.25, 1.25]
sim.star["tform"] = SimArray([9.9, 5.0], "Gyr")
sim.star["H"] = np.array([0.74, 0.75])
sim.star["Fe"] = np.array([0.001, 0.0005])
sim.star["O"] = np.array([0.005, 0.003])
sim.star["metals"] = np.array([0.02, 0.01])

gas = sim.gas
gas["pos"][:] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
gas["vel"][:] = 50 * np.asarray(gas["pos"])
gas["rho"] = SimArray([1, 2, 3, 4], "1e6 Msol kpc^-3")
gas["temp"] = SimArray([2, 3, 4, 5], "1e6 K")
gas["tcool"] = SimArray([1, 2, 3, 4], "Gyr")
gas["smooth"] = SimArray(np.full(4, 0.3), "kpc")
gas["nH"] = SimArray(np.full(4, 0.01), "cm^-3")
gas["ne"] = SimArray(np.full(4, 0.012), "cm^-3")
gas["cs"] = SimArray(np.full(4, 200.), "km s^-1")
gas["B"] = np.tile([0., 0., 2.], (4, 1))
gas["p"] = SimArray(np.full(4, 1e-12), "erg cm^-3")
```

## 盘内金属在哪里，晕内热压能支撑多少质量？

用恒星的主轴确定椭球方向。三个半轴依次对应正交矩阵的三列，边界点排除。椭球只筛选成员，径向分箱仍使用当前参考系。需要盘面半径时先让盘面与 xy 平面对齐。

```python
frame = p.PrincipalAxes(source=p.InertiaTensor().filter(FamilyFilter("star")))
stars = FamilyFilter("star") & Ellipsoid("2 kpc", "1 kpc", "0.5 kpc", axes=frame)
calc = Pipeline({
    "metal": p.ChemicalEvolution([0, 1, 2], age_edges=[0, 1, 10],
                                 metallicity_field="metals").filter(stars),
    "halo": p.HaloEquilibrium(["0 kpc", "0.5 kpc", "2 kpc"],
                              cosmic_baryon_fraction=0.16,
                              mean_molecular_weight=0.6, cooling_time_field="tcool"),
    "peak": p.CenterOffset(scale="2 kpc"),
})
data = CalculatorBase.from_key(calc.signature_key)(sim)
np.testing.assert_allclose(data["metal"]["metal_mass"].sum(), 6000)
np.testing.assert_allclose(data["peak"]["normalized_distance"], 0.5)
```

- `ChemicalEvolution` 默认按当前恒星质量加权，`family="gas"` 可测量气体。输入 H、Fe、O 和可选总金属丰度均为质量分数。默认太阳质量比来自 log ε(H, Fe, O) = (12, 7.50, 8.69) 及相应原子量，可覆盖 `solar_fe_h` 和 `solar_o_fe`。先逐粒子取对数再求均值。零丰度只影响对应对数及有效计数，线性元素质量照常累加。梯度按粒子质量拟合，数值为 dex/kpc。可对照不同组分的金属存量和已有金属通量。
- 化学剖面裸半径用 kpc，末端闭合。年龄以 Gyr 计，设置 `age_edges` 时排除负形成时间，`age_profile` 在同一空间选区内统计。这个关系描述当前成员，无法单独确定形成位置。
- `HaloEquilibrium` 的裸边界用快照位置单位，球壳左闭右开。外缘内气体与恒星质量之和除以总质量得到重子比例，除以指定宇宙重子比例得到保留率。中点给出自由落体时间、静水平衡质量及其与真实包围质量的比值。压强按粒子体积加权，可直接输入热压、用比内能或假定平均分子量。压强梯度仅在连续有气体的壳层间估计，保留符号。冷却时间或冷却率字段可用于计算 `cooling_to_free_fall`。
- `CenterOffset` 默认给出从最低势点到气体密度峰的位移。若快照缺少 `phi`，可明确指定 `reference=p.CenPos("com")` 比较质心。可用 `box_size` 启用立方周期盒最小镜像。

如需整体的元素**数目比**，可参考[星系样本示例](galaxy_populations.zh-CN.md) 中的
`AbundanceProfile`。它先汇总各元素再对比值取对数。丰度不均匀时，这个结果和上面的逐粒子对数均值有差异。

## 卫星经过的气体是否足以剥离盘面？

先排除卫星自身的束缚气体。壳层按内含外不含取样，环境密度为质量和除以粒子体积和，温度和整体速度按质量加权。`ram_pressure` 为密度乘卫星与气体相对速度的平方。薄盘正面迎风时，`stripping_pressure` 用 2πGΣ气体Σ恒星 估计恢复压力。比值超过 1 提示剥离条件成立，无法据此确定质量损失率。

```python
restoring = p.stripping_pressure(SimArray(5., "Msol pc^-2"), SimArray(50., "Msol pc^-2"))
wind = p.SatelliteEnvironment("2 kpc", inner_radius="0.5 kpc",
                              velocity=(100, 0, 0), restoring_pressure=restoring)(gas)
catalogue = SimArray([[0., 0., 0.], [1., 2., 3.], [9., 0., 0.]], "Mpc")
local = p.neighbour_density(catalogue, k=1, box_size="10 Mpc", projection="z")
np.testing.assert_allclose(local["distance"].in_units("Mpc")[0], 1)
ranked = p.neighbour_environment(catalogue, [1, 2, 3], boxsize="10 Mpc", radius="2 Mpc",
                                 orders=(1,), sightline_axis=2, half_depth="5 Mpc")
reused = p.neighbour_density(ranked, k=1, mean_density="0.03 Mpc^-2")
np.testing.assert_allclose(reused["overdensity"], local["overdensity"])
assert wind["count"] == 3
```

- 将已有的 `ParticleTrajectories` 与快照号到同参考系气体视图的映射传给 `p.orbit_environment(tracks, snapshots, "20 kpc", query_index=0)`。也可传入按快照号加载的函数。保留原顺序和缺测原因，空壳返回 NaN。
- 星表每行一个目标。`neighbour_density` 排除自身，以第 k 近邻距离求 k/V，沿指定轴投影时用 k/A。周期盒默认用样本数除以盒体积或面积作均值。无周期盒时给定 `mean_density` 才计算过密度 δ。重合造成的零半径和邻居不足时密度未定义。用 `NeighbourDensity` 可对当前粒子选区执行同一测量。

传入 `NeighbourEnvironment` 时，按原目标顺序复用已测距离。排名保留
`sightline_axis`、`half_depth` 与 `length_unit`。省略 `projection` 时沿用原几何，
显式指定的方向与原测量冲突时会报错。请给出与参考样本和视深相符的平均数密度。
无单位距离按 kpc 解释。球半径与视线半深均包含边界，树筛选候选后用原坐标复核。

## 从像素和视线提取谱线

像素按前两条坐标轴排列。剩余坐标轴的正方向对应正速度。数据立方保存每个通道的积分量，可指定粒子权重或体发射率。选择 `atomic_mass` 会启用热展宽，和仪器高斯宽度按方差相加。速度窗口外的信号不会重新分回窗口内。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

grid = Bin1D("x", edges=[-1, 0.5, 2]) @ Bin1D("y", edges=[-1, 0.5, 2])
channels = np.linspace(-1000, 1000, 257)
cube = p.PPVCube(grid, channels, atomic_mass="16 m_p", instrumental_sigma="20 km s^-1")(gas)
slit = np.array([[True, False], [True, False]])
pv = p.position_velocity(cube, axis="x", mask=slit)
np.testing.assert_allclose(pv.sum(axis=0), p.ppv_spectrum(cube, mask=slit))
with TemporaryDirectory() as folder:
    p.write_ppv(cube, Path(folder) / "line.h5")

ray = p.Sightline((0, 0, -1), (0, 0, 2), "nH", velocity_edges=channels,
                  electron_field="ne", magnetic_field="B", magnetic_unit="uG")(gas)
np.testing.assert_allclose(ray["velocity_column"].sum(), ray["column_density"])
field = p.MagneticDiagnostics(magnetic_unit="uG")(gas)
np.testing.assert_allclose(field["plasma_beta"], 2 * np.pi)
```

- PPV 光谱和位置–速度图要求选中像元的各通道都有观测值。孔径成员未知也会使求和失败。选区外的缺测无影响。全有效掩码包装保留权重单位。
- `absorption_line` 的累积量在透明区间形成平台时，5%、50% 和 95% 分位点取首次达到目标的边界。计算时考虑单位换算给边界带来的舍入误差。视线按光深加权时直接使用通道内的柱密度积分。方法版本见 [ADR-102](adr/0102-observation-inputs-and-geometry.zh-CN.md)。
- 速度裸数用 km/s。孔径掩码顺序为 (x, y)，和立方前两维一致。HDF5 导出保留几何与单位，拒绝覆盖现有文件。示例临时目录会自动清理。
- `Sightline` 在起止点之间积分三次样条核，裸坐标用 kpc，`smooth` 视为 h，支撑半径为 2h。只有落在线段内的核贡献才进入结果。可传物理数密度或元素质量分数、原子质量及可选离子比例。沿线速度以指向终点为正。`velocity_column` 是各速度通道的柱密度，未包含吸收截面和辐射转移。视线热展宽另需 `thermal_broadening=True`。
- `MagneticDiagnostics` 在当前速度系中给出磁压、等离子体 β、阿尔芬速度和马赫数。原始场需声明 G、mG、uG、nG 或 T，已有高斯制单位的场直接换算。自行还原共动或代码缩放。零磁场的比值为 NaN。视线色散量 DM 用 pc cm⁻³，旋转量 RM 用 rad m⁻²，正磁场指向终点。未加宇宙学红移因子。

## 区分二维亮区和三维团块

在同一气体选区中比较投影连通域、粒子成团和速度结构。

```python
peaks = p.ImageClumps("1 cm^-2", field="column_density",
                      source=p.ColumnDensity(grid, "nH"))(gas)
groups = p.ParticleClumps("1.5 kpc", density_thresholds=(1e5, 2e6),
                          min_particles=2)(gas)
flow = p.Turbulence(neighbours=3)(gas)
pairs = p.VelocityStructureFunction(["0 kpc", "1 kpc", "2 kpc"])(gas)
np.testing.assert_allclose(flow["divergence"], 150)
assert pairs["count"].sum() == 6
np.testing.assert_array_equal(groups['parent'], [0, 1])
```

- `ImageClumps` 或 `segment_image` 支持 4 或 8 连通，返回图像顺序 (y, x) 的标签及各区的 Gini 和 M20。对非均匀像素的面亮度可指定 `surface_brightness=True`。
- `ParticleClumps` 按连接长度分组。递增密度阈值用 M☉/kpc³。标签 0 为未分组，正整数为跨层唯一编号。第 i 行对应编号 i+1，`parent=0` 表示根。不同层会重复包含粒子，质量应逐层分析。用 `binding=True` 调用 `SelfBinding`，此时须先展开周期盒并省略 `box_size`。
- `Turbulence` 在邻域中拟合速度梯度，给出散度、涡量和无迹剪切。几何退化时导数为 NaN。马赫数使用当前参考系和显式声速，`sound_speed_field=None` 可省略它。结构函数按距离左闭右开分箱，每对不同位置的粒子计一次。二阶总量等于纵向与横向之和。计算分批执行，覆盖全选区时耗时仍可能随粒子数平方增长。

## 多能段 X 射线

这里用两个温度节点和两个能道演示积分。实际分析应提供与所选气体和丰度约定匹配的谱表。

```python
model = p.xray_band_table([1e6, 1e7], [0.5, 2., 8.],
                          [[2e-23, 1e-23], [3e-23, 4e-23]])
maps = p.XRayBands(model, bins=grid)(gas)
soft = maps["bands"]["soft"]["luminosity"]
hard = maps["bands"]["hard"]["photon_luminosity"]
assert np.isfinite(maps["hardness_ratio"][0, 0])
```

温度用 K，能道边界用 keV。每个能道内的能量系数视为常数，单位为 erg cm³ s⁻¹ keV⁻¹，乘 nₑ nH 和粒子体积后积分。可选密度轴为氢核数密度，表的维度依次为温度、可选密度、能道。可选金属谱表须配合以太阳为单位的金属丰度字段。按 log T 和可选 log nH 线性插值，超出模型范围会报错。

默认软硬能段为 0.5–2 和 2–8 keV，指定红移后按 1+z 换算到源系。光子率在实际重叠区间内积分能量倒数。硬度比为 (H−S)/(H+S)，分母为零时返回 NaN。自定义能段时指定 `hardness=(软段名, 硬段名)` 或 `None`。省略网格可计算总光度。面亮度为本征值，未施加距离衰减、吸收或仪器响应。
