# 物理量测量

[English](README.md) · [包导航](../README.zh-CN.md) · [维护指引](AGENTS.md) · [属性迁移对照表](../calculate/bins/MIGRATION.md)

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
下表按分析任务列出公开名称，链接直达实现。处理已测量的结果时，见[目录与演化史](../analysis/README.zh-CN.md)和[数据产品](../products/README.zh-CN.md)。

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

| 任务 | 实现模块 | 测量内容 | 公开名称 |
| --- | --- | --- | --- |
| `base` | [properties/sums.py](../extensions/properties/sums.py) | 当前粒子选择的总量 | `ParamSum` |
| `base` | [properties/base.py](../extensions/properties/base.py) | 包围给定质量比例的半径及密度 | `ParamContain`、`RadiusAtSurfaceDensity`、`SurfaceDensity`、`VolumeDensity` |
| `base` | [calculate/nodes/properties.py](../calculate/nodes/properties.py) | 粒子测量接口 | `PropertyBase` |
| `generic` | [properties/generic.py](../extensions/properties/generic.py) | 中心、角动量、旋转支撑和维里半径 | `AngMomVec`、`CenPos`、`CenVel`、`KappaRot`、`KappaRotMean`、`SpinParam`、`VirialRadius` |
| `inertia` | [properties/inertia.py](../extensions/properties/inertia.py) | 相对当前原点的惯量张量 | `InertiaTensor` |
| `inertia` | [postprocessors/inertia.py](../extensions/postprocessors/inertia.py) | 由惯量张量得到主惯量与主轴 | `PrincipalAxes` |
| `shape` | [properties/shape.py](../extensions/properties/shape.py) | 椭球壳轴比、主轴和顺行旋转动能比例 | `EllipsoidProfile`、`KappaCo` |
| `spin` | [properties/spin.py](../extensions/properties/spin.py) | 各半径组分的自旋错位和反转质量比例 | `SpinProfile` |
| `spin` | [kernels/vectors.py](../kernels/vectors.py) | 角动量矢量之间的夹角 | `spin_angle_deg` |
| `dynamics` | [properties/dynamics.py](../extensions/properties/dynamics.py) | 旋转曲线、盘稳定性、速度各向异性和环带傅里叶模 | `FourierModes`、`RotationCurve`、`ToomreQ`、`VelocityAnisotropy` |
| `dynamics` | [kernels/dynamics.py](../kernels/dynamics.py) | 由旋转曲线求本轮频率 | `epicyclic_frequency` |
| `potential` | [analysis/potential.py](../analysis/potential.py) | 拟合、比较和保存[引力势模型](../../docs/orbits.zh-CN.md) | `PotentialModel`、`direct_field`、`fit_cylindrical_potential`、`fit_potential`、`isochrone_potential`、`particle_field` |
| `potential` | [analysis/adaptive.py](../analysis/adaptive.py) | 依据分区受力与力矩误差选择展开 | `fit_adaptive_potential`、`potential_targets` |
| `potential` | [analysis/potential_quality.py](../analysis/potential_quality.py) | 检验势场与重放精度测量 | `potential_quality`、`replay_quality` |
| `potential` | [properties/potential.py](../extensions/properties/potential.py) | 球谐与柱谐展开计算器 | `AdaptiveExpansion`、`CylindricalExpansion`、`PotentialExpansion` |
| `torque` | [properties/torque.py](../extensions/properties/torque.py) | [引力矩测量](../../docs/torque.zh-CN.md)与源和目标之间的交换 | `GravitationalTorque`、`TorqueMatrix` |
| `torque` | [analysis/torque.py](../analysis/torque.py) | 保存逐粒子受力并做空间汇总 | `TorqueResult` |
| `torque` | [postprocessors/torque.py](../extensions/postprocessors/torque.py) | 径向剖面与有符号二维图 | `TorqueMap`、`TorqueProfile` |
| `virial` | [analysis/virial.py](../analysis/virial.py) | 物理二阶矩和分源张量收支 | `VirialResult`、`tensor_virial` |
| `gas_virial` | [analysis/gas_virial.py](../analysis/gas_virial.py) | 固定体积中的气体维里项 | `eulerian_virial` |
| `virial` | [histories/virial.py](../analysis/histories/virial.py) | 固定粒子群和固定体积的时间导数与力学对照 | `eulerian_history`、`virial_history` |
| `virial` | [properties/virial.py](../extensions/properties/virial.py) | 分源粒子张量和气体应力 | `GasVirial`、`TensorVirial` |
| `virial` | [postprocessors/virial.py](../extensions/postprocessors/virial.py) | 复用加速度并测量边界项 | `VirialFromTorque`、`VirialSurface`、`virial_surface` |
| `orbits` | [analysis/actions.py](../analysis/actions.py) | 瞬时[作用量与角变量](../../docs/actions.zh-CN.md) | `ActionAngles`、`orbital_actions` |
| `orbits` | [analysis/focal_scan.py](../analysis/focal_scan.py) | 分段检验轨道焦距与作用量稳定性 | `FocalScan`、`scan_focal_lengths` |
| `orbits` | [analysis/action_fit.py](../analysis/action_fit.py) | 从积分轨道拟合生成函数 | `OrbitActionFit`、`fit_orbit_actions` |
| `orbits` | [analysis/guiding.py](../analysis/guiding.py) | 导引半径和稳定圆轨道分支 | `GuidingOrbits`、`guiding_centre` |
| `orbits` | [postprocessors/actions.py](../extensions/postprocessors/actions.py) | 作用量和导引中心计算器 | `FitOrbitActions`、`GuidingCentre`、`OrbitalActions` |
| `stellar` | [analysis/histories/migration.py](../analysis/histories/migration.py) | 跨时刻[恒星迁移](../../docs/migration.zh-CN.md) | `RadialMigration`、`radial_migration` |
| `stellar` | [analysis/histories/migration_budget.py](../analysis/histories/migration_budget.py) | 迁移矩阵和两端质量收支 | `MigrationInterval`、`MigrationMatrix` |
| `orbits` | [analysis/orbits.py](../analysis/orbits.py) | 静态势和刚性旋转势中的测试粒子轨道 | `OrbitTrack`、`integrate_orbit` |
| `schwarzschild` | [analysis/schwarzschild/starts.py](../analysis/schwarzschild/starts.py) | 观测样本和系统采样的轨道初值 | `OrbitStarts`、`orbit_starts`、`start_space` |
| `schwarzschild` | [analysis/schwarzschild/library.py](../analysis/schwarzschild/library.py) | [固定势下的轨道库](../../docs/schwarzschild.zh-CN.md) | `OrbitLibrary`、`build_library` |
| `stellar` | [properties/stellar.py](../extensions/properties/stellar.py) | 在共同势场中测量恒星特征 | `StellarKinematics` |
| `stellar` | [postprocessors/stellar.py](../extensions/postprocessors/stellar.py) | 分解恒星并[绘制各成分](../../docs/stellar_maps.zh-CN.md) | `StellarDecomposition`、`StellarMaps` |
| `stellar` | [analysis/stellar.py](../analysis/stellar.py) | 检查恒星标签、概率和轨道诊断 | `StellarComponents`、`StellarFeatures` |
| `stellar` | [analysis/histories/components.py](../analysis/histories/components.py) | 对齐成分质量收支和粒子身份 | `ComponentHistory`、`ComponentTransition`、`compare_components`、`component_history` |
| `orbits` | [postprocessors/orbits.py](../extensions/postprocessors/orbits.py) | 对上游势模型积分和分析 | `OrbitFrequencies`、`OrbitIntegration`、`PotentialQuality`、`PotentialTides` |
| `schwarzschild` | [postprocessors/schwarzschild.py](../extensions/postprocessors/schwarzschild.py) | 从上游轨迹归约驻留时间 | `OrbitOccupations` |
| `frequencies` | [analysis/frequencies.py](../analysis/frequencies.py) | 频率图、频率漂移、共振与候选轨道族 | `FrequencyMap`、`frequency_map` |
| `frequencies` | [kernels/frequencies.py](../kernels/frequencies.py) | 在连续频率上求谱线、振幅和相位 | `naff` |
| `bars` | [postprocessors/bars.py](../extensions/postprocessors/bars.py) | 由已测量的傅里叶模求相干棒结构 | `BarStructure` |
| `bars` | [kernels/bars.py](../kernels/bars.py) | 由数组求棒振幅、相位与范围 | `bar_structure` |
| `bar_pattern_speed` | [properties/_dehnen_result.py](../extensions/properties/_dehnen_result.py) | 保存的模式速度与误差 | `DehnenResult` |
| `bar_pattern_speed` | [properties/bar_pattern_speed.py](../extensions/properties/bar_pattern_speed.py) | 直接用加窗粒子估计棒角度、模式速度、标准误和相关系数 | `DehnenBar` |
| `binding` | [properties/binding.py](../extensions/properties/binding.py) | 孤立选区的能量与迭代剔除非束缚粒子 | `IterativeUnbinding`、`SelfBinding` |

## 气体、恒星与反馈

[恒星形成与盘风](../../docs/formation_and_feedback.zh-CN.md) · [气体动力学与分辨率](../../docs/gas_dynamics.zh-CN.md)

`RadialMassFlux` 在当前参考系中以流入为负、流出为正。`RadialTransport` 按球壳和温度区间返回质量、金属质量与动能通量。

可向 `RadialTransport`、`CGMProfile` 传入列表或一维数值数组来复用径向网格。
即使后续修改输入数组，配方也会保留原始边界、温度分界和单位。`PlanarTransport`
以同样方式保存高度边界。气体区间不含上界。`StarFormationHistory` 保存时间分箱、
近期成星时间窗口和径向分箱，各直方图均包含最后一个上界。若用计算器作为边界，
它仍会按本次输入求值。

| 任务 | 实现模块 | 测量内容 | 公开名称 |
| --- | --- | --- | --- |
| `species` | [properties/species.py](../extensions/properties/species.py) | 气体组分、电子和冷却项 | `GasSpecies` |
| `thermochemistry` | [properties/thermochemistry.py](../extensions/properties/thermochemistry.py) | [平衡电离、氢分配与壳层质量](../../docs/thermochemistry.zh-CN.md) | `HydrogenPartition`、`IonizationEquilibrium`、`SpeciesBudget` |
| `ionization` | [products/ionization.py](../products/ionization.py) | 本地文件与内嵌的平衡表 | `interpolate_ionization`、`ionization_table`、`load_ionization_table` |
| `species` | [postprocessors/species.py](../extensions/postprocessors/species.py) | 从气体组分测量中提取单个字段 | `GasSpeciesField` |
| `cgm` | [properties/cgm.py](../extensions/properties/cgm.py) | 各温度相的质量和体积占比、熵代理量、冷却时间与发射量 | `CGMProfile` |
| `directional` | [properties/directional.py](../extensions/properties/directional.py) | 分方向测量星系周介质剖面 | `DirectionalCGM` |
| `flows` | [properties/flows.py](../extensions/properties/flows.py) | 带符号的壳层通量、分相输运和盘风 | `PlanarTransport`、`RadialMassFlux`、`RadialTransport` |
| `flows` | [postprocessors/flows.py](../extensions/postprocessors/flows.py) | 由测得的通量求质量负载 | `MassLoading` |
| `winds` | [properties/winds.py](../extensions/properties/winds.py) | 风的速度分位数和动量通量 | `WindProfile` |
| `star_formation` | [properties/star_formation.py](../extensions/properties/star_formation.py) | 恒星形成史、近期形成率、气体与恒星形成面密度 | `StarFormationHistory`、`StarFormationLaw`、`StarFormationRate` |
| `abundance` | [properties/abundance.py](../extensions/properties/abundance.py) | 元素质量、数目比、相对丰度和径向梯度 | `AbundanceProfile` |
| `chemistry` | [properties/chemistry.py](../extensions/properties/chemistry.py) | 金属收支、丰度梯度和恒星年龄分布 | `ChemicalEvolution` |
| `accretion` | [properties/accretion.py](../extensions/properties/accretion.py) | 黑洞吸积、爱丁顿比和反馈功率 | `BlackHoleAccretion` |
| `accretion` | [kernels/accretion.py](../kernels/accretion.py) | 由数组计算黑洞光度和反馈状态 | `black_hole_accretion` |
| `equilibrium` | [properties/equilibrium.py](../extensions/properties/equilibrium.py) | 重子保留率、静水平衡质量与冷却 | `HaloEquilibrium` |
| `freefall` | [properties/freefall.py](../extensions/properties/freefall.py) | 自由落体和冷却时间 | `FreeFallProfile` |
| `jeans` | [properties/jeans.py](../extensions/properties/jeans.py) | 评估粒子样本中引力坍缩的分辨率 | `JeansAnalysis` |
| `jeans` | [kernels/jeans.py](../kernels/jeans.py) | 金斯尺度 | `jeans_scales` |
| `magnetism` | [properties/magnetism.py](../extensions/properties/magnetism.py) | 磁压、等离子体 β、阿尔芬马赫数、盘磁场和宇宙线分压 | `CosmicRayPressure`、`DiscMagneticField`、`MagneticDiagnostics` |
| `turbulence` | [properties/turbulence.py](../extensions/properties/turbulence.py) | 马赫数、局地梯度、压力平衡、涡量来源和结构函数 | `FieldGradients`、`LocalGasDynamics`、`Turbulence`、`VelocityStructureFunction` |
| `shocks` | [properties/shocks.py](../extensions/properties/shocks.py) | 激波标记、耗散和方向跳变候选 | `DirectionalShocks`、`ShockDiagnostics`、`shock_jumps` |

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

新增测量时可参考共用的[目录辅助函数](../kernels/catalogue_groups.py)。

条件百分位数、叠加剖面和事件窗口在有限样本中按从零起算的秩
`(n - 1) * p / 100` 线性插值。`stack_events(..., weight_by="galaxy")`
会先对每个星系在该时间偏移处的测量取中位数，每个星系贡献一个值。
加权分箱和离散逆累积分布查询见[加权测量约定](../../docs/adr/0054-weighted-query-contract.md)。

| 任务 | 实现模块 | 测量内容 | 公开名称 |
| --- | --- | --- | --- |
| `membership` | [analysis/catalogues/membership.py](../analysis/catalogues/membership.py) | 粒子归属、低分辨率污染和示踪粒子关联 | `ParticleMembership`、`TracerParent`、`ZoomContamination`、`map_tracer_parents`、`particle_membership`、`zoom_contamination` |
| `crossmatch` | [analysis/catalogues/crossmatch.py](../analysis/catalogues/crossmatch.py) | 用共享 ID 或外部对应表匹配不同目录的天体 | `CatalogueMatches`、`CataloguePair`、`crossmatch_catalogues`、`external_matches` |
| `matching` | [analysis/catalogues/matching.py](../analysis/catalogues/matching.py) | 分层抽样与对照匹配 | `ControlMatch`、`StratifiedSample`、`match_controls`、`stratified_sample` |
| `neighbours` | [analysis/catalogues/neighbours.py](../analysis/catalogues/neighbours.py) | 周期盒近邻、伴星系质量比和孤立度 | `NeighbourEnvironment`、`neighbour_environment` |
| `environment` | [properties/environment.py](../extensions/properties/environment.py) | 近邻密度、中心偏移和卫星星系冲压 | `CenterOffset`、`NeighbourDensity`、`SatelliteEnvironment` |
| `environment` | [analysis/catalogues/environment.py](../analysis/catalogues/environment.py) | 星表密度、剥离和轨道环境 | `neighbour_density`、`orbit_environment`、`stripping_pressure` |
| `clustering` | [analysis/catalogues/clustering.py](../analysis/catalogues/clustering.py) | 周期聚类与邻居红星系比例 | `NeighbourRedFraction`、`PeriodicCorrelation`、`neighbour_red_fraction`、`periodic_correlation` |
| `population` | [analysis/catalogues/population.py](../analysis/catalogues/population.py) | 质量函数、条件分位数、主序偏移、淬火比例和叠加剖面 | `ConditionalPercentiles`、`MassFunction`、`ProfileStack`、`StarFormingSequence`、`conditional_percentiles`、`mass_function`、`stack_profiles`、`star_forming_sequence` |
| `alignment` | [analysis/catalogues/alignment.py](../analysis/catalogues/alignment.py) | 跨对象和时刻对齐、分组统计与误差 | `AlignedResults`、`ResultStack`、`align_results`、`stack_results` |

## 演化史与事件

[气体与星系演化史](../../docs/gas_and_histories.zh-CN.md)

| 任务 | 实现模块 | 测量内容 | 公开名称 |
| --- | --- | --- | --- |
| `assembly` | [analysis/histories/assembly.py](../analysis/histories/assembly.py) | 主支质量组装、粒子首次落入与落入前热历史 | `AssemblyHistory`、`FirstCrossing`、`InfallHistory`、`assembly_history`、`first_infall` |
| `splashback` | [analysis/histories/splashback.py](../analysis/histories/splashback.py) | 首次轨道转向与粒子分类 | `SplashbackEvents`、`splashback_events` |
| `halo_boundary` | [analysis/histories/halo_boundary.py](../analysis/histories/halo_boundary.py) | 首次远心点分位数、角向单元与近期增长率 | `SplashbackRadius`、`splashback_radius` |
| `evolution` | [analysis/histories/evolution.py](../analysis/histories/evolution.py) | 保留缺测区间的主支自旋翻转 | `SpinChange`、`spin_flips` |
| `trajectories` | [properties/trajectories.py](../extensions/properties/trajectories.py) | 在单个快照中按粒子编号取样 | `ParticleSample` |
| `phase_space` | [properties/phase_space.py](../extensions/properties/phase_space.py) | 估计[六维相空间质量密度](../../docs/phase_space.zh-CN.md) | `PhaseSpaceDensity` |
| `phase_space` | [postprocessors/phase_space.py](../extensions/postprocessors/phase_space.py) | 将密度估计归约为质量和相体积曲线 | `PhaseSpaceDistribution` |
| `phase_space` | [analysis/phase_space.py](../analysis/phase_space.py) | 测量源粒子、独立探针或超额质量 | `PhaseSpaceCurve`、`PhaseSpaceEstimate`、`phase_space_density`、`phase_space_distribution` |
| `phase_space` | [analysis/histories/phase_space.py](../analysis/histories/phase_space.py) | 在共同密度阈值上比较追踪的粒子群 | `MixingHistory`、`PhaseSpaceMixing` |
| `trajectories` | [analysis/histories/trajectories.py](../analysis/histories/trajectories.py) | 粒子轨迹、喷出和返回区间 | `ParticleTrajectories`、`RecyclingEvent`、`particle_trajectories` |
| `angular_momentum` | [analysis/histories/angular_momentum.py](../analysis/histories/angular_momentum.py) | 固定 ID 与控制体积的角动量预算 | `AngularMomentumBudget`、`angular_momentum_budget` |
| `filaments` | [analysis/histories/filaments.py](../analysis/histories/filaments.py) | 以指定分支为基准对比多个快照 | `filament_history` |
| `track_environment` | [analysis/histories/track_environment.py](../analysis/histories/track_environment.py) | 轨迹环境、相驻留时间和冲压积分 | `TrajectoryEnvironment`、`phase_residence`、`trajectory_environment` |
| `events` | [analysis/histories/events.py](../analysis/histories/events.py) | 阈值穿越与并合前后变化 | `EvolutionEvent`、`merger_changes`、`threshold_crossings` |
| `windows` | [analysis/histories/windows.py](../analysis/histories/windows.py) | 事件时间窗口、样本叠加、淬火与复燃 | `EventStack`、`EventWindow`、`event_windows`、`quenching_events`、`stack_events` |

## 投影测量与光谱

[星系环境与光谱](../../docs/environments_and_spectra.zh-CN.md) · [模拟测量](../../docs/simulation_measurements.zh-CN.md)

| 任务 | 实现模块 | 测量内容 | 公开名称 |
| --- | --- | --- | --- |
| `photometry` | [properties/photometry.py](../extensions/properties/photometry.py) | 恒星光度和星等 | `StellarPhotometry` |
| `photometry` | [analysis/photometry.py](../analysis/photometry.py) | 图像的等光度线形状 | `isophote_shape` |
| `kinematics` | [properties/kinematics.py](../extensions/properties/kinematics.py) | 投影速度矩 | `ProjectedKinematics` |
| `kinematics` | [analysis/kinematics.py](../analysis/kinematics.py) | 在像素或孔径内合并速度矩 | `combine_kinematics` |
| `observables` | [properties/observables.py](../extensions/properties/observables.py) | 本征 X 射线面亮度与热、运动学 SZ 信号 | `GasProjection`、`gas_projection_image` |
| `apertures` | [postprocessors/apertures.py](../extensions/postprocessors/apertures.py) | X 射线与 SZ 孔径积分、峰位和质心偏移 | `GasAperture`、`gas_aperture` |
| `observation` | [postprocessors/observation.py](../extensions/postprocessors/observation.py) | 观测几何、X 射线通量、吸收程和视场体积 | `XRayObservation`、`absorption_path`、`observation_geometry`、`survey_volume`、`xray_observation` |
| `lensing` | [kernels/lensing.py](../kernels/lensing.py) | 透镜几何及由数组计算的图和径向剖面 | `lensing_geometry`、`lensing_map`、`lensing_profile` |
| `lensing` | [postprocessors/lensing.py](../extensions/postprocessors/lensing.py) | 由上游结果计算透镜图 | `LensingMap` |
| `lensing` | [properties/lensing.py](../extensions/properties/lensing.py) | 粒子投影透镜剖面 | `LensingProfile` |
| `xray` | [properties/xray.py](../extensions/properties/xray.py) | 等离子体光谱表、能量和光子发射率、多能段光度与硬度比 | `XRayBands`、`apec_band_table`、`xray_band_table`、`xray_emissivity` |
| `spectroscopy` | [properties/spectroscopy.py](../extensions/properties/spectroscopy.py) | 类光谱温度与辐射加权速度矩 | `SpectroscopicTemperature` |
| `columns` | [properties/columns.py](../extensions/properties/columns.py) | 粒子柱密度 | `ColumnDensity` |
| `columns` | [postprocessors/columns.py](../extensions/postprocessors/columns.py) | 上游柱密度图的覆盖率 | `CoveringFraction` |
| `columns` | [calculate/bins/gas_maps.py](../calculate/bins/gas_maps.py) | 环带或扇区内达到阈值的面积比例 | `covering_fraction` |
| `sightlines` | [properties/sightlines.py](../extensions/properties/sightlines.py) | 视线柱密度、速度分布、色散量与旋转量 | `Sightline` |
| `absorption` | [postprocessors/absorption.py](../extensions/postprocessors/absorption.py) | 吸收线与柱密度分布 | `SightlineAbsorption`、`absorption_line`、`column_density_distribution`、`sightline_absorption` |
| `line_profiles` | [analysis/line_profiles.py](../analysis/line_profiles.py) | Voigt 轮廓与仪器展宽 | `voigt_spectrum` |
| `ppv` | [properties/ppv.py](../extensions/properties/ppv.py) | 位置–位置–速度数据立方 | `PPVCube` |
| `ppv` | [kernels/ppv.py](../kernels/ppv.py) | 已测 PPV 数据的数组计算 | `position_velocity`、`ppv_spectrum` |
| `ppv` | [posts/ppv.py](../extensions/posts/ppv.py) | 积分光谱和位置–速度图 | `PositionVelocity`、`PPVSpectrum` |
| `ppv` | [products/ppv.py](../products/ppv.py) | 将数据立方写入 HDF5 | `write_ppv` |

## 空间场与结构

[投影观测量、流动和统计](../../docs/observations_and_flows.zh-CN.md) · [宇宙网与潮汐各向异性](../../docs/cosmic_web.zh-CN.md)

若已选好分箱图像，用 [`.image.clumps()`](../calculate/bins/README.zh-CN.md) 或 `calculate.ImageClumps`。`properties.ImageClumps` 保留 `source=` 与 `field=` 形式。

| 任务 | 实现模块 | 测量内容 | 公开名称 |
| --- | --- | --- | --- |
| `fields` | [properties/fields.py](../extensions/properties/fields.py) | 粒子场沉积和 SPH 场采样 | `ParticleDeposit`、`SPHSample` |
| `fields` | [postprocessors/fields.py](../extensions/postprocessors/fields.py) | 采样上游网格 | `GridSample` |
| `cosmic_web` | [postprocessors/cosmic_web.py](../extensions/postprocessors/cosmic_web.py) | 完整周期网格上的引力与速度环境 | `TidalAnisotropy`、`TWeb`、`VWeb`、`t_web`、`tidal_anisotropy`、`v_web` |
| `fields` | [kernels/grids.py](../kernels/grids.py) | 在网格上对数组插值 | `sample_grid` |
| `leaf_grid` | [properties/leaf_grid.py](../extensions/properties/leaf_grid.py) | 构建自适应叶网格 | `LeafGrid` |
| `leaf_grid` | [kernels/leaf_grid.py](../kernels/leaf_grid.py) | 叶网格沉积、梯度、采样和射线 | `leaf_deposit`、`leaf_gradient`、`leaf_ray`、`leaf_sample` |
| `grid_rays` | [util/camera.py](../util/camera.py) | 观测几何 | `Camera` |
| `grid_rays` | [postprocessors/grid_rays.py](../extensions/postprocessors/grid_rays.py) | 由上游网格求射线或离轴投影 | `GridRay`、`OffAxisProjection` |
| `grid_rays` | [kernels/grid_rays.py](../kernels/grid_rays.py) | 由网格数组计算射线传输和投影 | `grid_ray`、`off_axis_projection`、`ray_transfer` |
| `grid_rays` | [util/rays.py](../util/rays.py) | 沿射线投影网格场 | `project_grid` |
| `voronoi` | [properties/voronoi.py](../extensions/properties/voronoi.py) | 可移植的物理气体生成点与标量场，按需投影 | `VoronoiMeasurement` |
| `streamlines` | [postprocessors/streamlines.py](../extensions/postprocessors/streamlines.py) | 追踪已测量的矢量场 | `Streamline` |
| `streamlines` | [properties/streamlines.py](../extensions/properties/streamlines.py) | 追踪 SPH 矢量场 | `SPHStreamline` |
| `streamlines` | [kernels/streamlines.py](../kernels/streamlines.py) | 从网格积分流线 | `streamline` |
| `clumps` | [postprocessors/clumps.py](../extensions/postprocessors/clumps.py) | 分割已测图像 | `ImageClumps`、`segment_image` |
| `clumps` | [properties/clumps.py](../extensions/properties/clumps.py) | 识别粒子团块 | `ParticleClumps` |
| `clump_catalogue` | [properties/clump_catalogue.py](../extensions/properties/clump_catalogue.py) | 测量粒子团块性质 | `ClumpCatalogue` |
| `clump_catalogue` | [postprocessors/clump_catalogue.py](../extensions/postprocessors/clump_catalogue.py) | 汇总上游网格团块测量 | `GridClumpCatalogue` |
| `clump_catalogue` | [kernels/clump_catalogue.py](../kernels/clump_catalogue.py) | 由网格团块数组构建星表 | `grid_clump_catalogue` |
| `surfaces` | [postprocessors/surfaces.py](../extensions/postprocessors/surfaces.py) | 在上游网格场中求团块、等值面和通量 | `GridClumps`、`IsoSurface`、`SurfaceMassFlux`、`SurfaceVolumeFlux` |
| `surfaces` | [kernels/surfaces.py](../kernels/surfaces.py) | 由数组求团块树、三角网格曲面和通量 | `ClumpTree`、`clump_tree`、`grid_clumps`、`iso_surface`、`surface_mass_flux`、`surface_volume_flux`、`triangular_surface` |
| `surface_transport` | [postprocessors/surface_transport.py](../extensions/postprocessors/surface_transport.py) | 多场曲面统计、矢量积分及输运 | `AngularMomentumFlux`、`SurfaceIntegral`、`SurfaceStatistics`、`SurfaceTransport`、`angular_momentum_flux`、`surface_integral`、`surface_statistics`、`surface_transport` |
| `filaments` | [postprocessors/filaments.py](../extensions/postprocessors/filaments.py) | 从空间网格和图像[提取丝状结构](../../docs/filaments.zh-CN.md) | `FilamentSkeleton`、`filament_skeleton` |
| `filaments` | [kernels/filaments.py](../kernels/filaments.py) | 分支几何、沿线标架与距离 | `filament_distance`、`filament_frame`、`filament_graph` |
| `filament_matching` | [kernels/filament_matching.py](../kernels/filament_matching.py) | 按双向弧长覆盖率匹配示踪物 | `match_filaments` |
| `filament_profiles` | [postprocessors/filament_profiles.py](../extensions/postprocessors/filament_profiles.py) | 沿分支测量线质量、宽度和各场剖面 | `FilamentProfile`、`filament_profile` |
| `filament_transport` | [postprocessors/filament_transport.py](../extensions/postprocessors/filament_transport.py) | 定向圆盘与侧面通量 | `FilamentTransport`、`filament_transport` |
| `velocity_spectrum` | [postprocessors/velocity_spectrum.py](../extensions/postprocessors/velocity_spectrum.py) | 周期网格上的压缩、旋转及密度加权速度谱 | `DensityVelocitySpectrum`、`density_velocity_spectrum`、`velocity_spectrum` |

## 统计与数据产品

[从粒子分块到观测光锥](../../docs/grids_and_lightcones.zh-CN.md)

| 任务 | 实现模块 | 测量内容 | 公开名称 |
| --- | --- | --- | --- |
| `bin_statistics` | [properties/bin_statistics.py](../extensions/properties/bin_statistics.py) | 极值处的粒子属性 | `ParticleExtrema`、`sample_at_extrema` |
| `bin_statistics` | [postprocessors/conditional.py](../extensions/postprocessors/conditional.py) | 上游结果的条件分布 | `ConditionalDistribution` |
| `bin_statistics` | [calculate/bins/conditional.py](../calculate/bins/conditional.py) | 由分箱数值计算条件分布 | `conditional_distribution` |
| `particle_chunks` | [properties/particle_chunks.py](../extensions/properties/particle_chunks.py) | 分块读入粒子并汇总至固定剖面 | `ChunkedProfile`、`chunked_profile`、`iter_particle_chunks` |
| `particle_chunks` | [products/particle_chunks.py](../products/particle_chunks.py) | 从 HDF5 分块读入指定粒子字段 | `iter_hdf5_particles` |
| `arepo` | [products/arepo.py](../products/arepo.py) | [检查宇宙学 AREPO 快照并按区域读取](../../docs/arepo.zh-CN.md) | `ArepoSnapshot`、`inspect_arepo`、`iter_arepo_particles` |
| `products` | [products/grid.py](../products/grid.py) | 网格和数据立方的读写、分块遍历与归约 | `iter_product_chunks`、`read_product`、`reduce_product`、`write_fits`、`write_product` |
| `products` | [postprocessors/products.py](../extensions/postprocessors/products.py) | 各向同性空间功率谱 | `PowerSpectrum`、`power_spectrum` |
| `field_products` | [products/field_products.py](../products/field_products.py) | 多场 HDF5、FITS 和天球坐标 | `read_fields`、`sky_coordinates`、`write_fields` |
| `lightcone` | [analysis/lightcone.py](../analysis/lightcone.py) | 光锥壳层、投影和路径覆盖率 | `lightcone_projection`、`lightcone_shells` |
