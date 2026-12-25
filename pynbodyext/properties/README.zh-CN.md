# 物理量测量

[English](README.md) · [包导航](../README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md) · [属性迁移对照表](../calculate/bins/MIGRATION.zh-CN.md)

从 [`pynbodyext.properties`](__init__.py) 导入公开接口。属性计算器读取选定参考系中的粒子，
后处理器通过 `source=` 接收已测量的值。例如，在已居中且带长度和质量单位的快照 `sim` 上，
一次执行即可得到恒星的惯量张量和主轴。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import InertiaTensor, PrincipalAxes

tensor = InertiaTensor()
shape = Pipeline({"tensor": tensor, "frame": PrincipalAxes(source=tensor)})
result = shape.run(sim.star)
moments, axes = result.value["frame"]
```

`moments` 按主惯量升序排列。第 `i` 列 `axes[:, i]` 对应 `moments[i]`。
简并子空间中的方向不唯一。

上面的公开名称会按需加载实现。也可以直接从实现模块导入同一个类。

```python
from pynbodyext.extensions.properties.inertia import InertiaTensor
from pynbodyext.extensions.postprocessors.inertia import PrincipalAxes
```

按输入数据浏览[粒子测量](../extensions/properties/)和[单源后处理器](../extensions/postprocessors/)。
新增的独立计算器直接从定义它的模块导入。哪些具名操作会由所属框架自动发现，见[扩展指南](../extensions/README.zh-CN.md)。

每个格子取一个值或处理已测得的剖面时，见[分箱查询与后处理](../calculate/bins/README.zh-CN.md)。
下表按分析任务列出原有的导入路径，沿各模块的重新导出路径即可找到对应实现。

[粒子测量与动力学](#粒子测量与动力学) ·
[气体、恒星与反馈](#气体恒星与反馈) ·
[目录与星系样本](#目录与星系样本) ·
[演化史与事件](#演化史与事件) ·
[投影测量与光谱](#投影测量与光谱) ·
[空间场与结构](#空间场与结构) ·
[统计与数据产品](#统计与数据产品)

## 粒子测量与动力学

[参考系、单位与束缚判据](../../docs/galaxy_diagnostics.zh-CN.md) · [盘动力学与空间场](../../docs/fields_and_dynamics.zh-CN.md)

`KappaRot` 计算旋转动能之和与总动能之比，`KappaRotMean` 对每颗粒子的动能占比取等权平均。
二者都将 `vcxy²` 与 `ke` 换算到相同单位。`SurfaceDensity` 把裸数边界视为位置单位，
再按 `rxy` 的单位筛选粒子，环带两端均不包含。这三个配方的签名版本已升至 1。
若旧测量中相关字段使用了不同的单位比例，请重新测量。

单条 `Sightline` 和有限射线 SPH 相机共用样条积分，在射线两端分别裁剪。
`Sightline` 的签名已升至版本 1，下次运行时会重新测量长射线远端的小核贡献。

`DehnenBar` 在窗口内重新读取粒子，单独保存的环带 Fourier 剖面无法恢复这项估计及其误差。

| 导入模块 | 测量内容 | 公开名称 |
| --- | --- | --- |
| [base.py](base.py) | 总量、包围给定质量比例的半径及密度 | `ParamSum`、`ParamContain`、`VolumeDensity`、`SurfaceDensity`、`RadiusAtSurfaceDensity`、`PropertyBase` |
| [generic.py](generic.py) | 中心、角动量、旋转支撑和维里半径 | `CenPos`、`CenVel`、`AngMomVec`、`SpinParam`、`VirialRadius`、`KappaRot`、`KappaRotMean` |
| [inertia.py](structure/inertia.py) | 相对当前原点的转动惯量和主轴 | `InertiaTensor`、`PrincipalAxes` |
| [shape.py](structure/shape.py) | 椭球壳轴比、主轴和顺行旋转动能比例 | `EllipsoidProfile`、`KappaCo` |
| [spin.py](structure/spin.py) | 多组分角动量偏离、逆行质量占比和径向剖面 | `SpinProfile`、`spin_angle_deg` |
| [dynamics.py](structure/dynamics.py) | 旋转曲线、本轮频率、盘稳定性和速度各向异性 | `RotationCurve`、`epicyclic_frequency`、`ToomreQ`、`VelocityAnisotropy` |
| [bars.py](structure/bars.py) | 环带 Fourier 模式和棒结构 | `FourierModes`、`BarStructure`、`bar_structure` |
| [bar_pattern_speed.py](bar_pattern_speed.py) | 直接用加窗粒子估计棒角度、模式速度、标准误和相关系数 | `DehnenBar`、`DehnenResult` |
| [binding.py](structure/binding.py) | 孤立选区的自引力势能、质心系动能、气体内能和总能量 | `SelfBinding` |
| [unbinding.py](structure/unbinding.py) | 迭代剔除非束缚粒子 | `IterativeUnbinding` |

## 气体、恒星与反馈

[恒星形成与盘风](../../docs/formation_and_feedback.zh-CN.md) · [气体动力学与分辨率](../../docs/gas_dynamics.zh-CN.md)

`RadialMassFlux` 在当前参考系中以流入为负、流出为正。`RadialTransport` 按球壳和温度区间返回质量、金属质量与动能通量。

可向 `RadialTransport`、`CGMProfile` 传入列表或一维数值数组来复用径向网格。
即使后续修改输入数组，配方也会保留原始边界、温度分界和单位。`PlanarTransport`
以同样方式保存高度边界。气体区间不含上界。`StarFormationHistory` 保存时间分箱、
近期成星时间窗口和径向分箱，各直方图均包含最后一个上界。若用计算器作为边界，
它仍会按本次输入求值。

| 导入模块 | 测量内容 | 公开名称 |
| --- | --- | --- |
| [species.py](gas/species.py) | 气体组分、电子和冷却项 | `GasSpecies`、`GasSpeciesField` |
| [cgm.py](gas/cgm.py) | 各温度相的质量和体积占比、熵代理量、冷却时间与发射量 | `CGMProfile` |
| [directional.py](gas/directional.py) | 分方向测量星系周介质剖面 | `DirectionalCGM` |
| [flows.py](gas/flows.py) | 带符号的球壳流率、分相输运、盘风和质量负载 | `RadialMassFlux`、`RadialTransport`、`PlanarTransport`、`MassLoading` |
| [winds.py](gas/winds.py) | 风的速度分位数和动量通量 | `WindProfile` |
| [star_formation.py](gas/star_formation.py) | 恒星形成史、近期形成率、气体与恒星形成面密度 | `StarFormationHistory`、`StarFormationRate`、`StarFormationLaw` |
| [abundance.py](stellar/abundance.py) | 元素质量、数目比、相对丰度和径向梯度 | `AbundanceProfile` |
| [chemistry.py](stellar/chemistry.py) | 金属收支、丰度梯度和恒星年龄分布 | `ChemicalEvolution` |
| [accretion.py](accretion.py) | 黑洞吸积、爱丁顿比和反馈功率 | `BlackHoleAccretion`、`black_hole_accretion` |
| [equilibrium.py](gas/equilibrium.py) | 重子保留率、静水平衡质量与冷却 | `HaloEquilibrium` |
| [freefall.py](gas/freefall.py) | 自由落体和冷却时间 | `FreeFallProfile` |
| [jeans.py](gas/jeans.py) | Jeans 尺度与分辨率 | `JeansAnalysis`、`jeans_scales` |
| [magnetism.py](gas/magnetism.py) | 磁压、等离子体 β、阿尔芬马赫数、盘磁场和宇宙线分压 | `MagneticDiagnostics`、`DiscMagneticField`、`CosmicRayPressure` |
| [turbulence.py](gas/turbulence.py) | 马赫数、局地梯度、压力平衡、涡量来源和结构函数 | `Turbulence`、`FieldGradients`、`LocalGasDynamics`、`VelocityStructureFunction` |
| [shocks.py](gas/shocks.py) | 激波标记、耗散和方向跳变候选 | `ShockDiagnostics`、`DirectionalShocks`、`shock_jumps` |

## 目录与星系样本

[星系样本比较](../../docs/galaxy_populations.zh-CN.md)

分层抽样和统计完整目录时可以共用分箱边界。各列应按相同的对象顺序排列。
两个函数都纳入最后一个分箱的上边界，并排除分箱坐标被掩蔽或非有限的行。

```python
from pynbodyext.properties import conditional_percentiles, stratified_sample

log_mass = [9.2, 9.8, 10.1, 11.0]
sfr = [0.3, 0.7, 1.2, float("nan")]
edges = [9, 10, 11]
sample = stratified_sample(log_mass, edges, per_bin=1, seed=7)
summary = conditional_percentiles(log_mass, sfr, edges, percentiles=[50])
print(sample.indices)                  # 原目录中的行号
print(summary.population, summary.counts)  # 各箱有 [2 2] 个对象，其中 [2 1] 个的 SFR 为有限值
```

新增测量时可参考共用的[目录辅助函数](_catalogue.py)。

条件百分位数、叠加剖面和事件窗口在有限样本中按从零起算的秩
`(n - 1) * p / 100` 线性插值。`stack_events(..., weight_by="galaxy")`
会先对每个星系在该时间偏移处的测量取中位数，每个星系贡献一个值。
加权分箱和离散逆累积分布查询见[加权测量约定](../../docs/adr/0054-weighted-query-contract.md)。

| 导入模块 | 测量内容 | 公开名称 |
| --- | --- | --- |
| [membership.py](catalogues/membership.py) | 粒子归属、低分辨率污染和示踪粒子关联 | `particle_membership`、`zoom_contamination`、`map_tracer_parents`、`ParticleMembership`、`TracerParent`、`ZoomContamination` |
| [crossmatch.py](catalogues/crossmatch.py) | 用共享 ID 或外部对应表匹配不同目录的天体 | `crossmatch_catalogues`、`external_matches`、`CatalogueMatches`、`CataloguePair` |
| [matching.py](catalogues/matching.py) | 分层抽样与对照匹配 | `stratified_sample`、`match_controls`、`ControlMatch`、`StratifiedSample` |
| [neighbours.py](catalogues/neighbours.py) | 周期盒近邻、伴星系质量比和孤立度 | `neighbour_environment`、`NeighbourEnvironment` |
| [environment.py](catalogues/environment.py) | 近邻密度、中心偏移、卫星冲压和轨道环境 | `NeighbourDensity`、`neighbour_density`、`CenterOffset`、`SatelliteEnvironment`、`orbit_environment`、`stripping_pressure` |
| [clustering.py](catalogues/clustering.py) | 周期聚类与邻居红星系比例 | `periodic_correlation`、`neighbour_red_fraction`、`NeighbourRedFraction`、`PeriodicCorrelation` |
| [population.py](catalogues/population.py) | 质量函数、条件分位数、主序偏移、淬火比例和叠加剖面 | `mass_function`、`conditional_percentiles`、`star_forming_sequence`、`stack_profiles`、`ConditionalPercentiles`、`MassFunction`、`ProfileStack`、`StarFormingSequence` |
| [alignment.py](catalogues/alignment.py) | 跨对象和时刻对齐、分组统计与误差 | `align_results`、`stack_results`、`AlignedResults`、`ResultStack` |

## 演化史与事件

[气体与星系演化史](../../docs/gas_and_histories.zh-CN.md)

| 导入模块 | 测量内容 | 公开名称 |
| --- | --- | --- |
| [assembly.py](histories/assembly.py) | 主支质量组装、粒子首次落入与落入前热历史 | `assembly_history`、`first_infall`、`AssemblyHistory`、`FirstCrossing`、`InfallHistory` |
| [evolution.py](histories/evolution.py) | 保留缺测区间的主支自旋翻转 | `spin_flips`、`SpinChange` |
| [trajectories.py](histories/trajectories.py) | 粒子轨迹、喷出和返回区间 | `ParticleSample`、`particle_trajectories`、`ParticleTrajectories`、`RecyclingEvent` |
| [track_environment.py](histories/track_environment.py) | 轨迹环境、相驻留时间和冲压积分 | `trajectory_environment`、`phase_residence`、`TrajectoryEnvironment` |
| [events.py](histories/events.py) | 阈值穿越与并合前后变化 | `threshold_crossings`、`merger_changes`、`EvolutionEvent` |
| [windows.py](histories/windows.py) | 事件时间窗口、样本叠加、淬火与复燃 | `event_windows`、`stack_events`、`quenching_events`、`EventStack`、`EventWindow` |

## 投影测量与光谱

[星系环境与光谱](../../docs/environments_and_spectra.zh-CN.md) · [模拟测量](../../docs/simulation_measurements.zh-CN.md)

| 导入模块 | 测量内容 | 公开名称 |
| --- | --- | --- |
| [photometry.py](stellar/photometry.py) | 恒星多波段光度半径、颜色和等亮度区域 | `StellarPhotometry`、`isophote_shape` |
| [kinematics.py](observing/kinematics.py) | 投影视向速度、弥散、孔径转动支撑和位置角 | `ProjectedKinematics`、`combine_kinematics` |
| [observables.py](observing/observables.py) | 本征 X 射线面亮度与热、运动学 SZ 信号 | `GasProjection`、`gas_projection_image` |
| [apertures.py](observing/apertures.py) | X 射线与 SZ 孔径积分、峰位和质心偏移 | `GasAperture`、`gas_aperture` |
| [observation.py](observing/observation.py) | 观测几何、X 射线通量、吸收程和视场体积 | `observation_geometry`、`XRayObservation`、`absorption_path`、`survey_volume`、`xray_observation` |
| [lensing.py](observing/lensing.py) | 弱透镜会聚图和超额面密度 | `lensing_geometry`、`LensingMap`、`LensingProfile`、`lensing_map`、`lensing_profile` |
| [xray.py](observing/xray.py) | 等离子体光谱表、能量和光子发射率、多能段光度与硬度比 | `XRayBands`、`apec_band_table`、`xray_band_table`、`xray_emissivity` |
| [spectroscopy.py](observing/spectroscopy.py) | 类光谱温度与辐射加权速度矩 | `SpectroscopicTemperature` |
| [columns.py](observing/columns.py) | 元素与离子柱密度和面积覆盖率 | `ColumnDensity`、`CoveringFraction`、`covering_fraction` |
| [sightlines.py](observing/sightlines.py) | 视线柱密度、速度分布、色散量与旋转量 | `Sightline` |
| [absorption.py](observing/absorption.py) | 吸收线与柱密度分布 | `absorption_line`、`SightlineAbsorption`、`sightline_absorption`、`column_density_distribution` |
| [line_profiles.py](observing/line_profiles.py) | Voigt 轮廓与仪器展宽 | `voigt_spectrum` |
| [ppv.py](observing/ppv.py) | 速度通道、孔径谱、位置–速度图和导出 | `PPVCube`、`ppv_spectrum`、`position_velocity`、`write_ppv`、`PositionVelocity`、`PPVSpectrum` |

## 空间场与结构

[投影观测量、流动和统计](../../docs/observations_and_flows.zh-CN.md)

若已选好分箱图像，用 [`.image.clumps()`](../calculate/bins/README.zh-CN.md) 或 `calculate.ImageClumps`。`properties.ImageClumps` 保留 `source=` 与 `field=` 形式。

| 导入模块 | 测量内容 | 公开名称 |
| --- | --- | --- |
| [fields.py](fields.py) | 粒子沉积和任意坐标采样 | `ParticleDeposit`、`GridSample`、`sample_grid`、`SPHSample` |
| [leaf_grid.py](spatial/leaf_grid.py) | 自适应叶网格、沉积、采样、射线和梯度 | `LeafGrid`、`leaf_deposit`、`leaf_sample`、`leaf_ray`、`leaf_gradient` |
| [grid_rays.py](spatial/grid_rays.py) | 穿格射线、有限深度斜投影和传递 | `Camera`、`GridRay`、`OffAxisProjection`、`ray_transfer`、`grid_ray`、`off_axis_projection`、`project_grid` |
| [voronoi.py](voronoi.py) | 可移植的物理气体生成点与标量场，按需投影 | `VoronoiMeasurement` |
| [streamlines.py](spatial/streamlines.py) | 网格和 SPH 流线 | `Streamline`、`SPHStreamline`、`streamline` |
| [clumps.py](spatial/clumps.py) | 图像连通域及粒子成团层次 | `ImageClumps`、`segment_image`、`ParticleClumps` |
| [clump_catalogue.py](spatial/clump_catalogue.py) | 团块物理量与筛选 | `ClumpCatalogue`、`GridClumpCatalogue`、`grid_clump_catalogue` |
| [surfaces.py](spatial/surfaces.py) | 网格团块树、等值面与通量 | `GridClumps`、`clump_tree`、`IsoSurface`、`SurfaceFlux`、`ClumpTree`、`grid_clumps`、`iso_surface`、`surface_flux`、`triangular_surface` |
| [surface_transport.py](surface_transport.py) | 多场曲面统计、矢量积分及输运 | `SurfaceStatistics`、`SurfaceIntegral`、`SurfaceTransport`、`surface_integral`、`surface_statistics`、`surface_transport` |
| [velocity_spectrum.py](velocity_spectrum.py) | 周期网格上的压缩、旋转及密度加权速度谱 | `velocity_spectrum`、`DensityVelocitySpectrum`、`density_velocity_spectrum` |

## 统计与数据产品

[从粒子分块到观测光锥](../../docs/grids_and_lightcones.zh-CN.md)

| 导入模块 | 测量内容 | 公开名称 |
| --- | --- | --- |
| [bin_statistics.py](bin_statistics.py) | 同址极值和条件累计分布 | `ParticleExtrema`、`ConditionalDistribution`、`conditional_distribution`、`sample_at_extrema` |
| [particle_chunks.py](particle_chunks.py) | 分块读取粒子并归并固定分箱剖面 | `ChunkedProfile`、`chunked_profile`、`iter_particle_chunks`、`iter_hdf5_particles` |
| [arepo.py](arepo.py) | [检查宇宙学 AREPO 快照并按区域读取](../../docs/arepo.zh-CN.md) | `ArepoSnapshot`、`inspect_arepo`、`iter_arepo_particles` |
| [products.py](products.py) | 多维数据分块、FITS 导出和功率谱 | `write_product`、`read_product`、`iter_product_chunks`、`reduce_product`、`write_fits`、`PowerSpectrum`、`power_spectrum` |
| [field_products.py](field_products.py) | 多场 HDF5、FITS 和天球坐标 | `write_fields`、`read_fields`、`sky_coordinates` |
| [lightcone.py](lightcone.py) | 光锥壳层、投影和路径覆盖率 | `lightcone_shells`、`lightcone_projection` |
