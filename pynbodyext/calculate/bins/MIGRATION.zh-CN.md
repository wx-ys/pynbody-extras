# 从 properties 迁移到分箱查询和后处理

[English](MIGRATION.md) · [分箱入门](README.zh-CN.md) · [原属性说明](../../properties/README.zh-CN.md) · [计算器契约](../REFERENCE.md)

`Profile` 描述科学结果。按计算需要的数据选择入口。

- 每个格子对应一个标量，用 `grid[key]`。选择参数时用 `plan.queries` 或 `grid.queries`，
  结果中同配置的多列共享一次测量。`queries.names()` 按几何条件列出候选量，不能保证快照含有所需字段。
- 对已测曲线或图像做运算，用 `field.profile` 或 `field.image`。依赖多列的操作从网格出发，
  例如 `grid.profile.spin_angle()` 和 `grid.kinematics()`。`plan.select(*keys)(sim)`
  一次取得同一网格的只读副本，之后可脱离粒子多次处理。
- 需要重新选粒子、动态上游物理输入、替代坐标系或完整专用数据产品时，继续使用属性计算器。
  例如 `DehnenBar` 在确定窗口后重新计算粒子通量，`EllipsoidProfile` 在迭代中重选成员。

## 迁移到共享测量

- 把单轴的筛选和变换移到完整网格。将 `x.filter(stars) @ y` 改为 `(x @ y).filter(stars)`。坐标计算器仍可有独立的可逆变换。
- 用 `plan.select(total="mass.sum", custom=calc)` 命名列。标量计算器与 `per_bin(calc, unit="Msol", empty=0)` 可共享一次测量。超大整数与 NaN 同列会损失精度时，可用 `grid.queries.apply(calc, empty=0)` 保留整数。
- 按需选择 CGM 统计量。有温度切分的热气体质量需要温度和质量。熵还需要电子密度。完整的 `CGMProfile` 仍需全部测量输入。
- 固定物理径向网格以 `r` 或 `rxy` 坐标判定成员。这会改变部分恰落边界的单精度粒子归属。方向、速度、整体光度半径和迭代椭球成员各自保留原有数值定义。请从原始粒子重测口径改变的配方，单独保留原已固定结果。见 [ADR-081](../../../docs/adr/0081-composable-grid-measurements.zh-CN.md)。

## 三个常用入口

下例假设 `sim` 已居中、扣除系统速度并对齐盘面，恒星有质量、位置、速度，
气体含无量纲的 O 和 H 元素质量分数。固定边界使两条路径可直接比较。

### 自旋和逆行质量分数

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", 0, "10 kpc", 40)
r = rings(sim)
angle = r.star["spin_angle_deg"]
spin = rings.queries.spin(reference=(0, 1, 0))
retro = r.star[spin.retrograde_fraction]
tilt = rings.profile.spin_angle(reference=(0, 1, 0))(sim.star)
```

自旋方向来自箱内总角动量。改变参考方向只需保存三个角动量分量即可重新求夹角。
逆行质量分数逐粒子判断符号，必须在测量阶段选好方向。裸数组用当前坐标系。

### 丰度梯度

```python
oh = rings.queries.abundance("O", "H", atomic_masses=(16, 1))
curve = r.gas[oh.log_abundance]
fit = curve.profile.abundance_gradient(fit_range_kpc=(1.0, 8.0))
print(fit.gradient_dex_per_kpc, fit.fit_count)
fit_job = rings[oh.log_abundance].profile.abundance_gradient(fit_range_kpc=(1.0, 8.0))
repeat = fit_job(sim.gas)
```

先分别加权累加两种质量分数，再取比值并用原子质量换算数目比。`log_abundance` 为
12 + log₁₀(O/H)，示例显式采用整数原子质量。若省略参数，内置 O 和 H 分别为 15.999 和 1.008。
太阳相对丰度需要 `solar_ratio`。指定 `source_fields` 后按名称选 `source_mass` 或 `source_fraction`。
梯度对物理箱中点作等权拟合，闭区间内不足两个有效点时返回 NaN。`ChemicalEvolution`
对单粒子对数丰度作质量加权，二者的梯度通常不同。

### 投影视向速度矩

```python
x = Bin1D("x", "-8 kpc", "8 kpc", 64)
y = Bin1D("y", "-8 kpc", "8 kpc", 48)
xy = x @ y
moments = xy.queries.kinematics()
velocity_map = xy[moments.velocity]
velocity = velocity_map(sim.star)
saved = xy.select(*moments.required)(sim.star)
ap = ("1 kpc", "3 kpc")
maps = saved.kinematics(apertures=ap)
direct = xy.kinematics(apertures=ap)(sim.star)
print(maps.apertures["lambda_r"], direct.apertures["v_over_sigma"])
```

`moments.required` 包含计数、权重、速度和弥散。`weight_field`、`band` 和
`systemic_velocity` 属于测量配置，离线调用须匹配。可离线修改 `psf`、`bin_num`、
孔径、轴比和位置角。混合像素时保留像素内部和均值之间的速度方差。
两个不同的连续笛卡尔轴确定投影平面，剩余轴正方向为退行。网格数据按 (x, y) 排列，
图像、PSF 和 `bin_num` 按 (y, x) 排列。用非方形图验证方向更直观。

## 已有存档

配方签名、网格边界、图像和存档现在能区分数值比例接近的单位。
例如 `1.23455 kpc` 和 `1.23457 kpc` 现在对应不同边界。数值可精确表示的旧单位标签保持不变。
若历史文件已截断比例，重新加载无法找回原值。请用原始单位和快照重新测量受影响的结果，
并用新配方的签名检索。单独保存速度或弥散图也无法还原重混合所需的全部速度矩。

### 何时重算

- 每个轴的显式 `edges`、`lows`、`highs` 都使用该坐标当前的单位。
  当半径单位为 kpc 时，可写 `edges=[0, 1.5]`。若需自动换算范围，
  可写 `Bin1D("r", 0, "1500 pc", 1)`。复用旧结果前请核对原始单位。
  若显式边界与坐标的单位比例不一致，需修正配方并从粒子重新测量，存档无法恢复成员归属。

- 匿名数组权重现在有独立的归档键，权重内容或单位改变时重新计算。旧版若把数组加权统计保存到
  无权键下，请从原始数据重算。显式数组权重每次查询需扫描数组，重复使用时可以传入同名粒子字段。
- 旧结果若依赖大整数边界、极薄环、单精度球壳边界、冷谱线或近期成星窗口端点，建议重新测量。
  球壳使用与位置一致的 `r` 来确定成员和内含质量。`vcirc` 也按真实物理轴检查，显示别名没有物理含义。
- 加窗棒速保留惯性系矩和协方差。`moments["rotating"]` 另外记录旋转参考系的量，
  避免近刚体旋转的误差在相减中消失。严格刚体的棒速误差为零时，角度与棒速的相关系数未定义。
- 统计插件使用正整数版本。归档值可以离线读取，重放配方时要提供其原始算法版本。
  替换算法后请提高版本，防止在同一身份下复用不同公式。

## 其余常用查询

表中 `q` 为网格或配方的 `.queries`。把返回的查询放入方括号取列。
同一行给出的物理条件须同时成立。`Field1D`、`Field2D`、`Field3D` 由选列的网格维度确定。
轴名、是否连续、粒子族与单位在实际测量时检查。字符串查找、动态插件和文件回放仍需运行时校验。

| 几何 | 示例 | 注意事项 |
| --- | --- | --- |
| `r` 或 `rxy` | `q.photometry("B", "V", magnitudes=True).color["B", "V"]` | 选恒星，颜色由相邻波段的总光度得到。线性光度可给零点 |
| `r` 或 `rxy` | `q.jeans().jeans_length` | 选气体，先算每个粒子的尺度，再按质量平均 |
| `rxy` | `q.lensing("1e9 Msol kpc^-2").kappa` | 包含内边界以内的质量。与动力学 `"kappa"` 分开 |
| `rxy` 或二维笛卡尔 | `q.star_formation(window="100 Myr").sfr` | 近期形成质量使用恒星出生信息。瞬时气体 SFR 用 `gas_sfr_field` 指明输入 |
| 连续球壳 `r` | `q.free_fall(boundary="strict").free_fall_time` | `include_rightmost=False`。壳中点内含质量和气体逐粒子配对比值分别处理 |
| 连续球壳 `r` | `q.equilibrium(cosmic_baryon_fraction=0.16).pressure_support` | `include_rightmost=False`。输入所有引力组分，示例宇宙重子分数需按所用模拟设定 |
| 连续球壳 `r` | `q.cgm(temperature_cuts=(1e5,)).phases[1].mass` | `include_rightmost=False`。选气体，恰好等于温度切点时归入高温相 |
| 二维笛卡尔 | `q.column_density("nH").column_density` | `.covering_fraction(threshold, radial_edges)` 直接处理该列，掩码按网格顺序 |
| 二维笛卡尔 | `q.gas_projection().compton_y` | 选气体。X 射线图须指定发射率或系数 |
| 二维笛卡尔 | `q.spectroscopy(min_temperature="1e6 K").dispersion` | 指定温度筛选，包含下限，排除上限 |
| 连续笛卡尔网格 | `q.deposit("mass", method="cic").density` | 总量可取密度。加权平均可取权重 |
| 通用分箱 | `q.extrema("rho").sample("vel", component=0)` | 并列极值取首个，检查 `valid` 和 `tie_count`。只在请求 ID 时读取标识字段 |
| 已测网格 | `grid.conditional("x")` | 默认对 `mass.sum` 求条件分布，保存计数以区分空箱与零和 |

## 全包核对

以下按 `pynbodyext.properties` 的导出模块列出类、函数和结果类型。每行给出新入口、
已有后处理或保留的科学原因。另有两个私有模块 `_gas` 和 `_neighbourhood`，负责输入验证与底层辅助计算。
`generic` 模块还单独公开 `PatternSpeed`，由全样本惯量矩及其时间导数测量整体棒速，保留该入口。
已有的 `PostprocessorBase` 也能接入计算器图。带专用输入的后处理可以继续消费原数据产品。

### 已提供分箱列或新的后处理入口

| 模块 | 公开接口 | 入口和边界 |
| --- | --- | --- |
| [spin](../../extensions/properties/spin.py) | `SpinProfile`、`spin_angle_deg` | `queries.spin` 与 `.profile.spin_angle`。动态参考方向和全局自旋仍可用属性。 |
| [abundance](../../extensions/properties/abundance.py) | `AbundanceProfile` | `queries.abundance` 与 `.profile.abundance_gradient`。保留全样本预算。 |
| [kinematics](../../extensions/properties/kinematics.py) | `ProjectedKinematics`、`combine_kinematics` | `queries.kinematics` 及 `.kinematics` 共享速度矩、像素合并和孔径算法。 |
| [bars](../../extensions/properties/dynamics.py) | `BarStructure`、`FourierModes`、`bar_structure` | `queries.fourier` 与 `.profile.bar`。峰值环棒速与加窗测量分开。 |
| [dynamics](../../extensions/properties/dynamics.py) | `RotationCurve`、`ToomreQ`、`VelocityAnisotropy`、`epicyclic_frequency` | 旋转、各向异性及三种 Q 见[入门](README.zh-CN.md)。外部引力曲线仍可传给属性。 |
| [photometry](../../extensions/properties/photometry.py) | `StellarPhotometry`、`isophote_shape` | `queries.photometry` 给星等与颜色，`.image.isophote` 在已测图像上取形状。全样本光半径需逐星排序。 |
| [star_formation](../../extensions/properties/star_formation.py) | `StarFormationHistory`、`StarFormationLaw`、`StarFormationRate` | `queries.star_formation` 给出空间成星律。总体速率与出生时间、里程碑使用原接口。 |
| [jeans](../../extensions/properties/jeans.py) | `JeansAnalysis`、`jeans_scales` | `queries.jeans` 给气体剖面。逐粒子诊断保留。 |
| [lensing](../../kernels/lensing.py) | `LensingMap`、`LensingProfile`、`lensing_geometry`、`lensing_map`、`lensing_profile` | `queries.lensing` 给透镜剖面。几何计算和处理完整质量投影的 `LensingMap` 保留。 |
| [equilibrium](../../extensions/properties/equilibrium.py) | `HaloEquilibrium` | `queries.equilibrium` 使用各组分内含质量和气体压强。缺气壳层截断压强差分。 |
| [cgm](../../extensions/properties/cgm.py) | `CGMProfile` | `queries.cgm` 按温度相选列。动态气体物种依赖仍通过属性传入。 |
| [freefall](../../extensions/properties/freefall.py) | `FreeFallProfile` | `queries.free_fall` 给球壳测量，单粒子时间及动态冷却源仍可用属性。 |
| [columns](../../extensions/properties/columns.py) | `ColumnDensity`、`CoveringFraction`、`covering_fraction` | `queries.column_density` 及单列 `.covering_fraction`，保留相态、掩码与角扇区。 |
| [observables](../../extensions/properties/observables.py) | `GasProjection`、`gas_projection_image` | `queries.gas_projection` 给各个标量图。已有投影配方可用 `.image("compton_y")`。 |
| [spectroscopy](../../extensions/properties/spectroscopy.py) | `SpectroscopicTemperature` | `queries.spectroscopy` 选择温度和视向速度矩，保留原热气体筛选。 |
| [fields](../../extensions/properties/fields.py) | `GridSample`、`ParticleDeposit`、`SPHSample`、`sample_grid` | `queries.deposit` 覆盖标量 NGP、CIC 和 SPH。向量沉积及任意位置采样保留。 |
| [bin_statistics](../../extensions/properties/bin_statistics.py) | `ConditionalDistribution`、`ParticleExtrema`、`conditional_distribution`、`sample_at_extrema` | `queries.extrema` 与 `.conditional`。任意标签分组、完整向量采样保留。 |
| [clumps](../../extensions/postprocessors/clumps.py) | `ImageClumps`、`ParticleClumps`、`segment_image` | `calculate.ImageClumps` 是 `ImagePost`。`.image.clumps(...)` 可直接调用，原 `properties.ImageClumps(source=..., field=...)` 适配历史配方。粒子连通性需要原始位置。 |
| [ppv](../../extensions/properties/ppv.py) | `PositionVelocity`、`PPVCube`、`PPVSpectrum`、`position_velocity`、`ppv_spectrum`、`write_ppv` | 生成含速度轴的立方体后可接 `.spectrum()` 和 `.position_velocity()`。线宽和通道沉积依赖粒子。 |
| [xray](../../extensions/properties/xray.py) | `XRayBands`、`xray_band_table` | 标定表与波段积分保留在测量层。`.image("soft", field="luminosity")` 将所选波段接到图像分析。 |

### 保留粒子测量或专用几何

| 模块 | 公开接口 | 入口和边界 |
| --- | --- | --- |
| [base](../../extensions/properties/base.py) | `ParamContain`、`ParamSum`、`PropertyBase`、`RadiusAtSurfaceDensity`、`SurfaceDensity`、`VolumeDensity` | 整体总量、包围分数、指定半径密度及反求半径依赖原始分布或指定孔径。 |
| [generic](../../extensions/properties/generic.py) | `AngMomVec`、`CenPos`、`CenVel`、`KappaRot`、`KappaRotMean`、`SpinParam`、`VirialRadius` | 定心、全局角动量、维里半径和转动能涉及整个样本的参考系。 |
| [bar_pattern_speed](../../extensions/properties/bar_pattern_speed.py) | `DehnenBar`、`DehnenResult` | 确定棒区后重新加窗，需要逐粒子速度和通量。 |
| [shape](../../extensions/properties/shape.py) | `EllipsoidProfile`、`KappaCo` | 全局顺转动能与迭代椭球壳成员。椭球壳的边界每轮变化。 |
| [inertia](../../extensions/properties/inertia.py) | `InertiaTensor`、`PrincipalAxes` | 整体张量和对应本征系。主轴属于已有张量后处理。 |
| [chemistry](../../extensions/properties/chemistry.py) | `ChemicalEvolution` | 空间和年龄联合选择，粒子对数丰度及带权回归。保留独立定义。 |
| [magnetism](../../extensions/properties/magnetism.py) | `CosmicRayPressure`、`DiscMagneticField`、`MagneticDiagnostics` | 粒子矢量、给定盘心和法向决定磁场基底。环反转可作为后续多列分析候选。 |
| [directional](../../extensions/properties/directional.py) | `DirectionalCGM` | 球壳加角向最近邻单元，需要立体角权重和原点排除。 |
| [winds](../../extensions/properties/winds.py) | `WindProfile` | 方向、极帽、速度阈值及通量加权分位数。结果同时含区域轴和分位数轴。 |
| [flows](../../extensions/properties/flows.py) | `MassLoading`、`PlanarTransport`、`RadialMassFlux`、`RadialTransport` | 球壳与平面穿越通量按相态、方向和速度切分。质量负载已是输运结果后处理。 |
| [species](../../extensions/properties/species.py) | `GasSpecies`、`GasSpeciesField` | 物种模型输出粒子字段。`GasSpeciesField` 从上游选列。 |
| [accretion](../../extensions/properties/accretion.py) | `BlackHoleAccretion`、`black_hole_accretion` | 黑洞吸积的专用输入和选择。 |
| [binding](../../extensions/properties/binding.py) | `SelfBinding` | 逐粒子束缚能及势能。 |
| [unbinding](../../extensions/properties/binding.py) | `IterativeUnbinding` | 每轮剔除非束缚成员并更新势。 |
| [environment](../../extensions/properties/environment.py) | `CenterOffset`、`NeighbourDensity`、`SatelliteEnvironment`、`neighbour_density`、`orbit_environment`、`stripping_pressure` | 中心、邻体、轨道和宿主环境需要空间检索或多个对象。 |
| [neighbours](../../analysis/catalogues/neighbours.py) | `NeighbourEnvironment`、`neighbour_environment` | 邻域搜索依赖个体位置。 |
| [clustering](../../analysis/catalogues/clustering.py) | `NeighbourRedFraction`、`PeriodicCorrelation`、`neighbour_red_fraction`、`periodic_correlation` | 邻体颜色与周期边界成对统计。 |
| [turbulence](../../extensions/properties/turbulence.py) | `FieldGradients`、`LocalGasDynamics`、`Turbulence`、`VelocityStructureFunction` | 局域邻域、梯度和粒子对结构函数。 |
| [shocks](../../extensions/properties/shocks.py) | `DirectionalShocks`、`ShockDiagnostics`、`shock_jumps` | 局域跳变和定向采样依赖空间邻域。 |
| [sightlines](../../extensions/properties/sightlines.py) | `Sightline` | 按视线取样并保留沿线粒子信息。 |
| [particle_chunks](../../extensions/properties/particle_chunks.py) | `ChunkedProfile`、`chunked_profile`、`iter_hdf5_particles`、`iter_particle_chunks` | 分块读取和有界内存归约使用独立的流式执行方式。 |
| [leaf_grid](../../extensions/properties/leaf_grid.py) | `LeafGrid`、`leaf_deposit`、`leaf_gradient`、`leaf_ray`、`leaf_sample` | 自适应叶单元拓扑，支持专用沉积、射线和梯度。 |
| [clump_catalogue](../../extensions/properties/clump_catalogue.py) | `ClumpCatalogue`、`GridClumpCatalogue`、`grid_clump_catalogue` | 粒子团目录需要原始成员。网格团目录已有专用后处理。 |
| [trajectories](../../extensions/properties/trajectories.py) | `ParticleSample`、`ParticleTrajectories`、`RecyclingEvent`、`particle_trajectories` | 逐 ID 采样后跨快照连接，保留事件与轨迹对象。 |
| [membership](../../analysis/catalogues/membership.py) | `ParticleMembership`、`TracerParent`、`ZoomContamination`、`map_tracer_parents`、`particle_membership`、`zoom_contamination` | 粒子身份、示踪粒子母体和污染选择依赖目录或粒子 ID。 |

### 保留已有产品处理、跨对象分析和数据接口

| 模块 | 公开接口 | 入口和边界 |
| --- | --- | --- |
| [absorption](../../extensions/postprocessors/absorption.py) | `SightlineAbsorption`、`absorption_line`、`column_density_distribution`、`sightline_absorption` | 已取样的视线和谱线合成，保留专用视线后处理。 |
| [line_profiles](../../analysis/line_profiles.py) | `voigt_spectrum` | Voigt 谱线卷积依赖谱线参数和波长或速度轴。 |
| [apertures](../../extensions/postprocessors/apertures.py) | `GasAperture`、`gas_aperture` | 气体产品的孔径积分已有后处理。 |
| [grid_rays](../../util/camera.py) | `GridRay`、`OffAxisProjection`、`grid_ray`、`off_axis_projection`、`ray_transfer` | 已有体网格射线与离轴投影后处理，需要三维几何。 |
| [streamlines](../../extensions/postprocessors/streamlines.py) | `SPHStreamline`、`Streamline`、`streamline` | 已有网格场积分，SPH 路径重新访问邻域。 |
| [surfaces](../../extensions/postprocessors/surfaces.py) | `ClumpTree`、`GridClumps`、`IsoSurface`、`SurfaceFlux`、`clump_tree`、`grid_clumps`、`iso_surface`、`surface_flux`、`triangular_surface` | 已有三维连通域、等值面和通量计算，需要拓扑与向量场。 |
| [surface_transport](../../extensions/postprocessors/surface_transport.py) | `SurfaceIntegral`、`SurfaceStatistics`、`SurfaceTransport`、`surface_integral`、`surface_statistics`、`surface_transport` | 已有三角曲面的积分、统计和输运后处理。 |
| [velocity_spectrum](../../extensions/postprocessors/velocity_spectrum.py) | `DensityVelocitySpectrum`、`density_velocity_spectrum`、`velocity_spectrum` | 密度与速度联合谱需要完整的多分量场。 |
| [products](../../products/grid.py) | `PowerSpectrum`、`iter_product_chunks`、`power_spectrum`、`read_product`、`reduce_product`、`write_fits`、`write_product` | 已有功率谱和产品读写，保留轴与单位元数据。 |
| [field_products](../../products/field_products.py) | `read_fields`、`sky_coordinates`、`write_fields` | 场的持久化和天空坐标转换。 |
| [observation](../../extensions/postprocessors/observation.py) | `XRayObservation`、`absorption_path`、`observation_geometry`、`survey_volume`、`xray_observation` | 已有观测响应后处理和观测几何。 |
| [lightcone](../../analysis/lightcone.py) | `lightcone_projection`、`lightcone_shells` | 红移壳和多平面投影。 |
| [population](../../analysis/catalogues/population.py) | `ConditionalPercentiles`、`MassFunction`、`ProfileStack`、`StarFormingSequence`、`conditional_percentiles`、`mass_function`、`stack_profiles`、`star_forming_sequence` | 星系样本统计、条件分位数和跨对象剖面叠加。 |
| [alignment](../../analysis/catalogues/alignment.py) | `AlignedResults`、`ResultStack`、`align_results`、`stack_results` | 多个结果对齐、堆叠。 |
| [assembly](../../analysis/histories/assembly.py) | `AssemblyHistory`、`FirstCrossing`、`InfallHistory`、`assembly_history`、`first_infall` | 并合树、组装史和首次穿越。 |
| [crossmatch](../../analysis/catalogues/crossmatch.py) | `CatalogueMatches`、`CataloguePair`、`crossmatch_catalogues`、`external_matches` | 多目录交叉匹配。 |
| [matching](../../analysis/catalogues/matching.py) | `ControlMatch`、`StratifiedSample`、`match_controls`、`stratified_sample` | 对照样本和分层抽样。 |
| [events](../../analysis/histories/events.py) | `EvolutionEvent`、`merger_changes`、`threshold_crossings` | 演化序列事件识别。 |
| [evolution](../../analysis/histories/evolution.py) | `SpinChange`、`spin_flips` | 跨时刻自旋变化。 |
| [track_environment](../../analysis/histories/track_environment.py) | `TrajectoryEnvironment`、`phase_residence`、`trajectory_environment` | 沿轨迹积分环境和相态驻留时间。 |
| [windows](../../analysis/histories/windows.py) | `EventStack`、`EventWindow`、`event_windows`、`quenching_events`、`stack_events` | 事件前后时间窗与叠加。 |
