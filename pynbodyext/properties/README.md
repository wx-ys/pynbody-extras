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
| 总量、包围给定质量比例的半径、体密度或面密度 | [base.py](base.py) 中的 `ParamSum`、`ParamContain`、`VolumeDensity`、`SurfaceDensity` |
| 中心、角动量、自旋 | [generic.py](generic.py) 中的 `CenPos`、`AngMomVec`、`SpinParam` |
| 球壳内的瞬时流率 | [flows.py](flows.py) 中的 `RadialMassFlux`，在当前参考系中计算，流入为负、流出为正 |
| 各温度相的质量、金属质量与动能通量 | [flows.py](flows.py) 中的 `RadialTransport`，按球壳和温度区间返回二维数组 |
| 各温度相的质量和体积占比、熵代理量、冷却时间与发射量 | [cgm.py](cgm.py) 中的 `CGMProfile` |
| 本征 X 射线面亮度与热、运动学 SZ 信号 | [observables.py](observables.py) 中的 `GasProjection` 和 `gas_projection_image` |
| 粒子轨迹、喷出和返回区间 | [trajectories.py](trajectories.py) 中的 `ParticleSample` 和 `particle_trajectories` |
| 主分支的阈值穿越与并合前后变化 | [events.py](events.py) 中的 `threshold_crossings` 和 `merger_changes` |
| 多组分角动量偏离、逆行质量占比、径向剖面 | [spin.py](spin.py) 中的 `SpinProfile` 和 `spin_angle_deg` |
| 沿主分支测量盘翻转 | [evolution.py](evolution.py) 中的 `spin_flips`，保留缺测区间 |
| 孤立选区的自引力势能、质心系动能、气体内能和总能量 | [binding.py](binding.py) 中的 `SelfBinding` |

[联合示例](../../docs/galaxy_diagnostics.zh-CN.md) 介绍参考系、物理单位、分箱边界和束缚判据。
[气体与演化史示例](../../docs/gas_and_histories.zh-CN.md) 介绍投影信号、穿越区间与并合测量。
