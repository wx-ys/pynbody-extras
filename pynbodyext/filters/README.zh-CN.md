# 粒子筛选

[English](README.md) · [包导航](../README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md)

在已居中的快照 `sim` 上，用同一个筛选条件查看布尔掩码或计算球内恒星质量。

```python
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import ParamSum

stars = FamilyFilter("star") & Sphere("30 kpc")
mask = stars(sim)
mass = ParamSum("mass").filter(stars)(sim)
```

用 `&`、`|`、`~` 组合条件。`&` 的两侧在同一份输入上求值。连续调用
`.filter(a).filter(b)` 也表示交集。若球半径需要从恒星本身计算，先把恒星视图
`sim.star` 传给测量，或给外层 `Pipeline` 绑定恒星筛选，给内层测量绑定球形筛选。

[filt.py](filt.py) 还提供圆盘、圆环、长方体和字段阈值筛选。
`Ellipsoid(a, b, c, axes=frame)` 接收三个半轴和正交方向矩阵，也可以把
[`PrincipalAxes` 计算器直接传给它](../../docs/environments_and_spectra.zh-CN.md)。
需要变更坐标系时参考[坐标变换](../transforms/README.zh-CN.md)。
