# 物理量测量

[包导航](../README.md) · [维护指引](AGENTS.md) · [属性迁移对照表](../calculate/bins/MIGRATION.md)

给定已居中、带长度和质量单位的快照 `sim`，可以在一次执行中得到恒星的惯量张量和主轴。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import InertiaTensor, PrincipalAxes

tensor = InertiaTensor()
shape = Pipeline({"tensor": tensor, "frame": PrincipalAxes(source=tensor)})
result = shape.run(sim.star)
moments, axes = result.value["frame"]
```

[inertia.py](inertia.py) 按主惯量升序排列。第 `i` 列 `axes[:, i]` 对应
`moments[i]`。简并子空间中的方向不唯一。

| 要测量的量 | 入口 |
| --- | --- |
| 分层抽样和对照匹配 | [matching.py](matching.py) 中的 `stratified_sample` 和 `match_controls` |
| 周期盒近邻、伴星系质量比和孤立度 | [neighbours.py](neighbours.py) 中的 `neighbour_environment` |
| 质量函数、条件分位数、主序偏移、淬火比例和叠加剖面 | [population.py](population.py) 中的 `mass_function`、`conditional_percentiles`、`star_forming_sequence` 和 `stack_profiles` |
| 椭球壳轴比、主轴和顺行旋转动能比例 | [shape.py](shape.py) 中的 `EllipsoidProfile` 和 `KappaCo` |
| 元素质量、数目比、相对丰度和径向梯度 | [abundance.py](abundance.py) 中的 `AbundanceProfile` |
| 主支质量组装、粒子首次落入与落入前热历史 | [assembly.py](assembly.py) 中的 `assembly_history` 和 `first_infall` |
| 总量、包围给定质量比例的半径、体密度或面密度 | [base.py](base.py) 中的 `ParamSum`、`ParamContain`、`VolumeDensity`、`SurfaceDensity` |
| 中心、角动量、自旋 | [generic.py](generic.py) 中的 `CenPos`、`AngMomVec`、`SpinParam` |
| 球壳内的瞬时流率 | [flows.py](flows.py) 中的 `RadialMassFlux`，在当前参考系中计算，流入为负、流出为正 |
| 各温度相的质量、金属质量与动能通量 | [flows.py](flows.py) 中的 `RadialTransport`，按球壳和温度区间返回二维数组 |
| 各温度相的质量和体积占比、熵代理量、冷却时间与发射量 | [cgm.py](cgm.py) 中的 `CGMProfile` |
| 本征 X 射线面亮度与热、运动学 SZ 信号 | [observables.py](observables.py) 中的 `GasProjection` 和 `gas_projection_image` |
| 粒子轨迹、喷出和返回区间 | [trajectories.py](trajectories.py) 中的 `ParticleSample` 和 `particle_trajectories` |
| 主分支的阈值穿越与并合前后变化 | [events.py](events.py) 中的 `threshold_crossings` 和 `merger_changes` |
| 恒星形成史、近期形成率、气体与恒星形成面密度 | [star_formation.py](star_formation.py) 中的 `StarFormationHistory`、`StarFormationRate` 和 `StarFormationLaw` |
| 盘风和质量负载 | [flows.py](flows.py) 中的 `PlanarTransport` 和 `MassLoading` |
| 事件时间窗口、样本叠加、淬火与复燃 | [windows.py](windows.py) 中的 `event_windows`、`stack_events` 和 `quenching_events` |
| 投影视向速度、弥散、孔径转动支撑和位置角 | [kinematics.py](kinematics.py) 中的 `ProjectedKinematics` 和 `combine_kinematics` |
| 元素与离子柱密度、面积覆盖率 | [columns.py](columns.py) 中的 `ColumnDensity`、`CoveringFraction` 和 `covering_fraction` |
| 类光谱温度与辐射加权速度矩 | [spectroscopy.py](spectroscopy.py) 中的 `SpectroscopicTemperature` |
| 元素丰度梯度、金属收支与年龄分布 | [chemistry.py](chemistry.py) 中的 `ChemicalEvolution` |
| 重子保留率、静水平衡质量与冷却 | [equilibrium.py](equilibrium.py) 中的 `HaloEquilibrium` |
| 卫星冲压和轨道环境 | [environment.py](environment.py) 中的 `SatelliteEnvironment`、`orbit_environment` 和 `stripping_pressure` |
| 近邻密度和气体峰偏移 | [environment.py](environment.py) 中的 `NeighbourDensity`、`neighbour_density` 和 `CenterOffset` |
| 速度通道、孔径谱、位置–速度图和导出 | [ppv.py](ppv.py) 中的 `PPVCube`、`ppv_spectrum`、`position_velocity` 和 `write_ppv` |
| 视线柱密度和速度分布、色散量与旋转量 | [sightlines.py](sightlines.py) 中的 `Sightline` |
| 图像连通域及粒子成团层次 | 选图后用 [`.image.clumps()`](../calculate/bins/README.md) 或 `calculate.ImageClumps`。旧 `source=` 入口、`segment_image` 和 `ParticleClumps` 见 [clumps.py](clumps.py) |
| 跨对象和时刻对齐、分组统计与误差 | [alignment.py](alignment.py) 中的 `align_results` 和 `stack_results` |
| 粒子沉积和任意坐标采样 | [fields.py](fields.py) 中的 `ParticleDeposit`、`GridSample`、`sample_grid` 和 `SPHSample` |
| 网格团块树、等值面与通量 | [surfaces.py](surfaces.py) 中的 `GridClumps`、`clump_tree`、`IsoSurface` 和 `SurfaceFlux` |
| 组分、电子和冷却物理量 | [species.py](species.py) 中的 `GasSpecies` 和 `GasSpeciesField` |
| 轨迹环境、相驻留和冲压积分 | [track_environment.py](track_environment.py) 中的 `trajectory_environment` 和 `phase_residence` |
| Jeans 尺度与分辨率 | [jeans.py](jeans.py) 中的 `JeansAnalysis` 和 `jeans_scales` |
| 团块物理量与筛选 | [clump_catalogue.py](clump_catalogue.py) 中的 `ClumpCatalogue`、`GridClumpCatalogue` 和 `grid_clump_catalogue` |
| 局地梯度、压力平衡和涡量来源 | [turbulence.py](turbulence.py) 中的 `FieldGradients` 和 `LocalGasDynamics` |
| 多场曲面统计、矢量积分及输运 | [surface_transport.py](surface_transport.py) 中的 `SurfaceStatistics`、`SurfaceIntegral` 和 `SurfaceTransport` |
| 观测几何、X 射线通量、吸收程和视场体积 | [observation.py](observation.py) 中的 `observation_geometry`、`XRayObservation`、`absorption_path` 和 `survey_volume` |
| 弱透镜会聚图和超额面密度 | [lensing.py](lensing.py) 中的 `lensing_geometry`、`LensingMap` 和 `LensingProfile` |
| 盘磁场和宇宙线分压 | [magnetism.py](magnetism.py) 中的 `DiscMagneticField` 和 `CosmicRayPressure` |
| 网格和 SPH 流线 | [streamlines.py](streamlines.py) 中的 `Streamline` 和 `SPHStreamline` |
| 穿格射线、有限深度斜投影和传递 | [grid_rays.py](grid_rays.py) 中的 `GridRay`、`OffAxisProjection` 和 `ray_transfer` |
| 激波标记、耗散和候选复核 | [shocks.py](shocks.py) 中的 `ShockDiagnostics`、`DirectionalShocks` 和 `shock_jumps` |
| 密度加权速度谱 | [velocity_spectrum.py](velocity_spectrum.py) 中的 `DensityVelocitySpectrum` 和 `density_velocity_spectrum` |
| 同址极值和条件累计分布 | [bin_statistics.py](bin_statistics.py) 中的 `ParticleExtrema` 和 `ConditionalDistribution` |
| 多维数据分块、FITS 导出和功率谱 | [products.py](products.py) 中的 `write_product`、`read_product`、`iter_product_chunks`、`reduce_product`、`write_fits` 和 `PowerSpectrum` |
| 分块读取粒子并归并固定分箱剖面 | [particle_chunks.py](particle_chunks.py) 中的 `ChunkedProfile`、`chunked_profile`、`iter_particle_chunks` 和 `iter_hdf5_particles` |
| 多场 HDF5、FITS 和天球坐标 | [field_products.py](field_products.py) 中的 `write_fields`、`read_fields` 和 `sky_coordinates` |
| 自适应叶网格、沉积、采样、射线和梯度 | [leaf_grid.py](leaf_grid.py) 中的 `LeafGrid`、`leaf_deposit`、`leaf_sample`、`leaf_ray` 和 `leaf_gradient` |
| 跨快照光锥和路径覆盖率 | [lightcone.py](lightcone.py) 中的 `lightcone_shells` 和 `lightcone_projection` |
| 旋转曲线、κ、Q 和速度各向异性 | [dynamics.py](dynamics.py) 中的 `RotationCurve`、`epicyclic_frequency`、`ToomreQ` 和 `VelocityAnisotropy` |
| 环带 Fourier 模式和棒结构 | [分箱剖面与峰值环](../calculate/bins/README.md)、[bars.py](bars.py) 中的 `FourierModes`、`BarStructure` 和 `bar_structure` |
| 加窗棒速与误差 | [DehnenBar](bar_pattern_speed.py) 直接使用粒子，返回角度、模式速度、标准误和相关系数 |
| 马赫数、速度梯度和结构函数 | [turbulence.py](turbulence.py) 中的 `Turbulence` 和 `VelocityStructureFunction` |
| 多能段光度、光子率和硬度比 | [xray.py](xray.py) 中的 `XRayBands` 和 `xray_band_table` |
| 磁压、等离子体 β 和阿尔芬马赫数 | [magnetism.py](magnetism.py) 中的 `MagneticDiagnostics` |
| 恒星多波段光度半径、颜色和等亮度区域 | [photometry.py](photometry.py) 中的 `StellarPhotometry` 和 `isophote_shape` |
| X 射线与 SZ 孔径积分、峰位和质心偏移 | [apertures.py](apertures.py) 中的 `GasAperture` 和 `gas_aperture` |
| 自由落体、冷却时间及迭代解绑 | [freefall.py](freefall.py) 中的 `FreeFallProfile` 和 [unbinding.py](unbinding.py) 中的 `IterativeUnbinding` |
| 风的速度分位数、动量通量与方向分辨的气体剖面 | [winds.py](winds.py) 中的 `WindProfile` 和 [directional.py](directional.py) 中的 `DirectionalCGM` |
| 粒子归属、低分辨率污染和示踪粒子关联 | [membership.py](membership.py) 中的 `particle_membership`、`zoom_contamination` 和 `map_tracer_parents` |
| 跨目录匹配和外部对应表 | [crossmatch.py](crossmatch.py) 中的 `crossmatch_catalogues` 和 `external_matches` |
| 周期聚类与邻居红星系比例 | [clustering.py](clustering.py) 中的 `periodic_correlation` 和 `neighbour_red_fraction` |
| 黑洞吸积、爱丁顿比和模型功率 | [accretion.py](accretion.py) 中的 `BlackHoleAccretion` 和 `black_hole_accretion` |
| 吸收线与柱密度分布 | [absorption.py](absorption.py) 中的 `absorption_line`、`SightlineAbsorption`、`sightline_absorption` 和 `column_density_distribution` |
| Voigt 轮廓与仪器展宽 | [line_profiles.py](line_profiles.py) 中的 `voigt_spectrum` |
| 周期速度场的压缩与旋转能谱 | [velocity_spectrum.py](velocity_spectrum.py) 中的 `velocity_spectrum` |
| 多组分角动量偏离、逆行质量占比、径向剖面 | [spin.py](spin.py) 中的 `SpinProfile` 和 `spin_angle_deg` |
| 沿主分支测量盘翻转 | [evolution.py](evolution.py) 中的 `spin_flips`，保留缺测区间 |
| 孤立选区的自引力势能、质心系动能、气体内能和总能量 | [binding.py](binding.py) 中的 `SelfBinding` |

[模拟测量示例](../../docs/simulation_measurements.zh-CN.md) 演示多波段测光、孔径、引力、目录与光谱分析。
[星系样本示例](../../docs/galaxy_populations.zh-CN.md) 展示样本、剖面及离线组装历史的联合分析。
[联合示例](../../docs/galaxy_diagnostics.zh-CN.md) 介绍参考系、物理单位、分箱边界和束缚判据。
[气体与演化史示例](../../docs/gas_and_histories.zh-CN.md) 介绍投影信号、穿越区间与并合测量。
[恒星形成与反馈示例](../../docs/formation_and_feedback.zh-CN.md) 介绍盘风、投影诊断和物理时间窗口。
[环境与光谱示例](../../docs/environments_and_spectra.zh-CN.md) 串联元素丰度、卫星轨道、气体结构与光谱。
[空间场与盘动力学示例](../../docs/fields_and_dynamics.zh-CN.md) 介绍稳定性、棒结构、堆叠、曲面通量和数据立方。

[气体分析示例](../../docs/gas_dynamics.zh-CN.md) 介绍物理输入、轨迹环境、分辨率、团块、局地动力学和曲面输运。

[投影观测量、流动和分箱统计](../../docs/observations_and_flows.zh-CN.md) 给出可连续运行的观测、空间场和统计示例。

[从粒子分块到观测光锥](../../docs/grids_and_lightcones.zh-CN.md) 介绍分块归并、多场交换、叶网格和跨快照投影。
