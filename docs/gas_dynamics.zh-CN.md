# 气体环境史、团块稳定性与输运

[English](gas_dynamics.md) · [空间场与曲面](fields_and_dynamics.zh-CN.md)

依次运行下面七段代码。合成样本中每立方 kpc 有一个气体单元，另有两颗静止的恒星。气体密度在一个平面上发生跃变。为单独验证各项测量，几个输入场独立指定，样本不描述自洽的气体演化。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D, Pipeline

sim = pynbody.new(gas=64, star=2)
sim["iord"] = np.arange(66)
sim["pos"] = SimArray(np.zeros((66, 3)), "kpc")
sim["vel"] = SimArray(np.zeros((66, 3)), "km s^-1")
sim["mass"] = SimArray(np.ones(66), "Msol")
gas = sim.gas
xyz = np.indices((4, 4, 4)).reshape(3, -1).T - 1.5
gas["pos"][:] = xyz
gas["vel"][:] = [10, 0, 0]
rho = np.where(xyz[:, 0] < 0, 3e6, 1e6)
gas["rho"] = SimArray(rho, "Msol kpc^-3")
gas["mass"][:] = rho
gas["temp"] = SimArray(np.full(64, 2e4), "K")
gas["cs"] = SimArray(np.full(64, 10.), "km s^-1")
gas["smooth"] = SimArray(np.ones(64), "kpc")
```

## 1. 气体组分与冷却

先确认模拟的丰度定义。`GasSpecies` 的首个参数为氢质量分数，可以是常量、字段名或由元素表名和从零开始的列号组成的二元组。例中电子丰度指每个氢核对应的电子数，冷却系数以加热为正，因此单位质量净损失率为 −Λ nH²/ρ。

```python
gas["xe"] = np.full(64, 0.8)
gas["xHI"] = np.full(64, 0.2)
gas["loss"] = SimArray(np.full(64, -1e-23), "erg cm^3 s^-1")
gas["u"] = SimArray(np.full(64, 150.), "km^2 s^-2")
species = p.GasSpecies(0.75, electron_abundance="xe", hi_fraction="xHI",
                       cooling_field="loss", cooling_basis="nH_squared",
                       positive="heating", thermal_field="u")
state = species(gas)
np.testing.assert_allclose(state["ne"], 0.8 * state["nH"])
cgm = p.CGMProfile([0, 1, 3], electron_field=species.field("ne"),
                   hydrogen_field=species.field("nH"),
                   cooling_time_field=species.field("cooling_time"))
profile = cgm(gas)
```

若输入为电子静质量占气体质量的比例，改用 `electron_mass_fraction`。H I、H II 和 H₂ 的输入默认指各自所含氢核的占比。相对全部气体的质量分数使用 `fraction_basis="gas"`。计算 `nH2` 时每两个氢核计一个分子。未指定的物种不推断，结果不写回快照。

`cooling_basis` 可选 `specific`、`volume`、`nH_squared`、`ne_nH`，`positive` 可选 `cooling` 或 `heating`。未标单位的原始输入需要通过 `density_units`、`cooling_units` 或 `thermal_units` 声明物理单位。输出的 `cooling_rate` 为正表示净冷却。净损失非正时冷却时间缺测。把冷却时间传给后续测量时使用模型声明的热能，传冷却率时使用后续测量自身的热能字段。

`CGMProfile`、`FreeFallProfile`、`HaloEquilibrium`、`ColumnDensity`、`Sightline`、`GasProjection`、`SpectroscopicTemperature` 和 `XRayBands` 的相应参数都能接受这种选择器。例如用 `number_field=species.field("nHI")` 测量中性氢。已有物理字段仍可直接传入字段名。单独计算体积的测量还需要带物理单位的 `rho`。筛选或变换作用于整个测量或流水线，保持粒子顺序一致。

## 2. 沿轨迹测量周围环境

示例的两帧复用相同样本。分析模拟时传入从快照号到气体选区的映射，或接收快照号的加载函数。每帧目标和环境必须共用空间和速度参考系，各帧保持相同的目标 ID 顺序。示踪粒子的宿主若会变化，先逐帧用 `map_tracer_parents` 关联宿主，再按稳定的示踪粒子 ID 堆叠。

```python
frame = p.ParticleSample(np.asarray(sim.star["iord"]))(sim.star)
tracks = p.particle_trajectories({1: frame, 2: frame})
env = p.trajectory_environment(tracks, {1: gas, 2: gas})
history = p.phase_residence(env, times_gyr={1: 0., 2: 0.1},
                            pressure_threshold="1e-15 dyn cm^-2")
np.testing.assert_allclose(history["residence_time"][:, 1], 0.1)
assert not history["transitions"].any()
```

用 `env.present` 查看目标是否存在，用 `env.reasons` 和 `env.coverage` 查看周围场的采样情况。SPH 的覆盖量为体积乘核函数的权重和。规则网格用 `method="grid"`。使用 `method="nearest"` 时，只有生成点真实、完整且边界正确，最近点 ID 和距离才可用于判断单元归属。

传入以 Gyr 为单位的递增时刻。每段有效相邻区间的两个端点各分一半时间，恰在阈值上的温度划入较热相。缺端点或快照号间隔超过 `max_snapshot_gap`（默认 1）时不计时、不记转移。冲压 ρ|v目标 − v气体|² 使用独立的有效区间做梯形积分。结合 `pressure_observed_time` 和 `above_threshold_time` 解读 `ram_pressure_integral`。

## 3. Jeans 分辨率

密度为 ρ、有效声速为 c 时，λJ = c √(π/Gρ)，MJ = πρ λJ³/6。已有数组可直接使用 `jeans_scales`。给出三维湍流弥散 σ 时，对声速平方加 σ²/3。可以用声速模型标签记录是否采用有效状态方程等假设。

```python
jeans = p.JeansAnalysis(Bin1D("r", edges=[0, 1, 3]), sound_speed_field="cs",
                        sound_speed_model="isothermal", min_length_ratio=4)
scales = jeans(gas)
assert scales["resolved"].shape == (64,)
assert "profile" in scales
```

默认用等体积立方体边长和粒子质量作比较。`length_field="smooth"` 表示平滑长，再加 `length_factor=2` 可表示两倍平滑长的核支撑半径。核内质量用 `mass_field`，也可指定固定的 `resolution_length` 和 `resolution_mass`。两个比值均须达到阈值，设为零可关闭对应的要求。全局 `unresolved_mass_fraction` 包括径向分箱范围以外的粒子。

## 4. 粒子和网格团块目录

在流水线中共享一次分组。这个例子在相同的两级密度阈值和规则采样下比较两类目录的逐节点质量。

```python
groups = p.ParticleClumps("1.1 kpc", density_thresholds=[5e5, 2e6],
                          min_particles=1)
clouds = p.ClumpCatalogue(groups, jeans=jeans, min_mass="1e6 Msol",
                          leaves_only=True)(gas)
assert clouds["selected_count"] == 1

x, y, z = [Bin1D(a, edges=[-2, -1, 0, 1, 2]) for a in "xyz"]
bins = x @ y @ z
mass = p.ParticleDeposit(bins)
speed = p.ParticleDeposit(bins, "vel", weight_field="mass")
parts = Pipeline({"grid": mass, "velocity": speed,
                  "sound_speed": p.ParticleDeposit(bins, "cs", weight_field="mass"),
                  "groups": p.GridClumps([5e5, 2e6], source=mass)})
cells = p.GridClumpCatalogue(source=parts, leaves_only=True)(gas)
np.testing.assert_allclose(cells["mass"], clouds["mass"])
```

结合 `id`、`parent`、`level`、`is_leaf` 查看 `selected`、`selected_count` 和逐行的 `reasons`。仅对互不重叠的节点求总质量，例如筛出的叶节点。密度峰位置、质量加权质心、等体积半径、三维速度弥散和 Jeans 统计均保持原始行序。可选量缺测时返回 NaN。周期质心相对首个成员作最小镜像展开，适用于紧致团块。

分组结果应随标签保存 `grid_axes` 和 `grid_edges`。目录校验轴序、物理格边界以及每个团块的物理体积。重排网格后重新分组。同一批单元可以取不同的场，组合前仍需核对来源和历元。

使用 `require_bound=True` 前先在 `ParticleClumps` 启用 `binding=True`。网格目录用密度乘体积求质量，给出声速后用最长网格边和单元质量评估分辨率，不套用粒子束缚能求解器。已有结果可调用 `grid_clump_catalogue(**parts(gas))`。跨时刻匹配时先选互不重叠的节点，再用 `crossmatch_catalogues` 并保留有歧义的匹配。

## 5. 局地受力与涡量来源

例中给定的引力加速度使平面两侧的压力梯度恰好平衡。分析模拟时应在同一批气体粒子上给出包含全部引力源的总加速度，也可通过 `potential_field` 计算 −∇Φ。

```python
gas["pressure"] = SimArray(5e8 - 1e6 * xyz[:, 0], "Msol km^2 s^-2 kpc^-3")
gas["grav"] = SimArray([-1e6, 0, 0] / rho[:, None], "km^2 s^-2 kpc^-1")
local = p.LocalGasDynamics(acceleration_field="grav")(gas)
np.testing.assert_allclose(local["hse_error"], 0, atol=1e-12)
assert local["support_valid"].all()
grad = p.FieldGradients({"pressure": "erg cm^-3", "vel": "km s^-1"})(gas)
```

同一次邻域拟合给出多个场的导数，最后一维为沿物理坐标 x、y、z 的导数，长度单位为 kpc。邻居不足或共面时检查 `gradient_valid`。残差为 ∇P − ρg，`hse_error` 为其模除以 |ρg|。加速度模不超过 `min_acceleration`（默认零）时相对误差缺测，`support_valid` 为假。单凭热压失衡无法确定湍流支撑。

令 ω = ∇×v。涡量物质导数中的斜压、压缩和拉伸项分别为 ∇ρ×∇P/ρ²、−ω∇·v 和 (ω·∇)v，三项之和未包括黏性和磁力。

## 6. 定向三角曲面上的输运

网格中心之间的平面面积为 9 kpc²，面上密度为 2 × 10⁶ Msol/kpc³，沿法向的速度为 10 km/s。

```python
mesh = p.IsoSurface("2e6 Msol kpc^-3", source=mass)
flux = p.SurfaceTransport(source=Pipeline({"surface": mesh,
                                           "velocity": speed, "density": mass}))(gas)
np.testing.assert_allclose(flux["mass"]["net"].in_units("Msol km s^-1 kpc^-1"), 1.8e8)
surface = mesh(gas)
stats = p.surface_statistics(surface, {"rho": mass(gas)}, fields={"rho": "density"})
np.testing.assert_allclose(stats["rho"]["mean"], 2e6)
volume = p.surface_integral(surface, speed(gas))
np.testing.assert_allclose(volume["net"].in_units("kpc^2 km s^-1"), 90)
```

使用不含速度通道的 xyz 空间网格。简单质量通量和完整输运都会在插值前拒绝网格中所有未掩码的负密度，通用权重仍可带符号。标量统计保留输入单位。对名为 T 的温度场，若源场提供了所需的宇宙学因子，可用 `stats["T"]["mean"].in_units("K", **stats["T"]["conversion_context"])` 换算。

曲面保留独立的顶点与面表，修改后应重新构造。积分时根据有向三角形复核传入的法向、面心与面积。面索引缺失会使几何无效，合法面上的速度缺失会降低对应覆盖率。`surface_integral` 各自按向量和权重的历元换算后再相乘。

自定义曲面可用 `triangular_surface`，各面顶点绕序需一致。积分在面元重心采样，沿法向为正。每项测量独立报告 `valid_area` 和 `coverage`。缺测面片不参与积分，也不外推至整个曲面。非空曲面若无有效面片，净通量为 NaN。`SurfaceStatistics` 和 `SurfaceIntegral` 可接收包含 `surface` 和多个具名标量或 `vector` 与可选 `weight` 的流水线。

`surface_transport` 返回质量、动能以及相对 `center`（裸数为 kpc）的角动量平流，角动量按法向穿越速度区分流入和流出。同时提供压力和比内能可计算焓平流。运动界面的 `surface_velocity` 只改变穿越速度，结果不含应力力矩和运动边界做功。高斯 cgs 制的 `magnetic_field` 可计算有向磁通量。仅在静止曲面测量理想磁流体的坡印廷通量时启用 `ideal_mhd=True`。
