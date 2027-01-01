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

`&` 和 `|` 都先求左侧。若左侧以 `revert=False` 保留位置变换，右侧就会读取变换后的
坐标。配方会记录这一顺序。上例中参数固定的只读条件仍可在交换左右后复用结果。
旧配方可能丢失了原始顺序。重建此类配方时会发出警告，固定版本的原值仍可按旧键读取。

[filt.py](filt.py) 还提供圆盘、圆环、长方体和字段阈值筛选。
`Ellipsoid(a, b, c, axes=frame)` 接收三个半轴和正交方向矩阵，也可以把
[`PrincipalAxes` 计算器直接传给它](../../docs/environments_and_spectra.zh-CN.md)。
需要变更坐标系时参考[坐标变换](../transforms/README.zh-CN.md)。

## 长方体的边界和体积

`Cuboid(x1, y1, z1, x2, y2, z2)` 用两个相对的顶点定义长方体。省略的
`y1` 和 `z1` 取 `x1` 的值。各轴省略的上界取该轴下界的相反数。
要选取以原点为中心的长方体，给出负的下界即可。

```python
from pynbodyext.filters import Cuboid

box = Cuboid("-1 kpc", "-2000 pc", "-3 kpc")
volume_kpc3 = box.volume().in_units("kpc^3")  # 2 × 4 × 6 = 48
mask = box(sim)
volume = box.volume(sim)  # 数值以快照位置单位的三次方计
```

不传快照时，`Cuboid(-1).volume()` 返回 8。每条轴都保留各自的宇宙学因子。例如，
`Cuboid("-1 kpc", "-2 kpc a", "-3 kpc h^-1")` 的体积为 `48 kpc^3 a h^-1`。
若同一轴两端使用不同的因子、混用非零裸数和带单位的长度，或坐标由计算器或
可调用对象给出，请传入 `sim`。

某轴的上界小于下界表示选区跨越周期边界。例如盒长为 10 kpc 时，
`Cuboid("8 kpc", "-1 kpc", "-1 kpc", "2 kpc")` 沿 x 轴的跨度为 4 kpc。
`volume(sim)` 在每条逆序轴上加一次盒长。缺少盒长或加一次后上界仍小于下界时，
会抛出 `ValueError`。返回值为几何体积。若选区比周期盒更宽，重叠区域会重复计入。

## 筛选已分类的恒星

在完整质量选区上计算[成分分解](../../docs/stellar_decomposition.zh-CN.md)，再用 `StellarComponent("cold_disk", source=plan)`
筛选。指定正的 `probability` 阈值时按对应列的概率筛选，省略时按硬标签筛选。
