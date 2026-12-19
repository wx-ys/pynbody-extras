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
