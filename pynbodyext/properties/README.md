# 物理量测量

[包导航](../README.md) · [维护指引](AGENTS.md)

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
| 多组分角动量偏离、逆行质量占比、径向剖面 | [spin.py](spin.py) 中的 `SpinProfile` 和 `spin_angle_deg` |
| 沿主分支测量盘翻转 | [evolution.py](evolution.py) 中的 `spin_flips`，保留缺测区间 |
| 孤立选区的自引力势能、质心系动能、气体内能和总能量 | [binding.py](binding.py) 中的 `SelfBinding` |

[星系样本示例](../../docs/galaxy_populations.zh-CN.md) 展示样本、剖面及离线组装历史的联合分析。
[联合示例](../../docs/galaxy_diagnostics.zh-CN.md) 介绍参考系、物理单位、分箱边界和束缚判据。
[气体与演化史示例](../../docs/gas_and_histories.zh-CN.md) 介绍投影信号、穿越区间与并合测量。
[恒星形成与反馈示例](../../docs/formation_and_feedback.zh-CN.md) 介绍盘风、投影诊断和物理时间窗口。
