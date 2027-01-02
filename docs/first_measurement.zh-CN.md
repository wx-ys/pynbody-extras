# 从三颗恒星到质量图

[English](first_measurement.md) · [分析指南](README.zh-CN.md) · [可运行示例](../examples/first_analysis.py)

## 第一次分箱

依次运行以下 Python 代码。先在内存中创建三颗恒星，前两颗落在同一个 x 区间，合计质量为 4 M☉。

```python
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D

sim = pynbody.new(star=3)
sim["pos"] = SimArray([[0.2, 0, 0], [0.8, 0, 0], [1.5, 0, 0]], "kpc")
sim["mass"] = SimArray([1.0, 3.0, 5.0], "Msol")

axis = Bin1D("x", edges=[0, 1, 2])
bins = axis(sim)
assert bins["mass.sum"].tolist() == [4.0, 5.0]
columns = bins.query("count", "mass.mean")
assert columns["count"].tolist() == [2, 1]
assert columns["mass.mean"].tolist() == [2.0, 5.0]
```

`axis["mass.sum"]` 创建可在其他快照上运行的配方，`bins["mass.sum"]` 读取已经测量的列。
一次取多列可用 `bins.query`。

## 测量恒星质量与半质量半径

如果使用真实数据，请先确定星系中心并处理周期边界。以下两项测量共用 30 kpc 球内的恒星选区。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import ParamContain, ParamSum

stars = FamilyFilter("star") & Sphere("30 kpc")
mass = ParamSum("mass")
r50 = ParamContain(0.5, method="inverted_cdf")
job = Pipeline({"mass": mass, "r50": r50}).filter(stars)
result = job.run(sim)
print(result.value["mass"].in_units("Msol"), result.value["r50"].in_units("kpc"))
```

这三颗恒星总质量为 **9 M☉**，前两颗只有 4 M☉，累积质量首次达到一半的位置是 **1.5 kpc**。
`inverted_cdf` 取这个采样半径，与 `r.icdf50@mass` 一致。
默认方法先扣除首个权重再插值，粒子质量不等时两者可能有明显差异。投影半径用 `cal_key="rxy"`。

用 `job(sim)` 直接取值，或用 `job.run(sim)` 获取带诊断信息的结果。
如果孔径由某一族粒子决定，请参考[嵌套选区](../pynbodyext/filters/README.zh-CN.md)。
将[可逆变换](../pynbodyext/transforms/README.zh-CN.md)绑定到流水线，退出时会恢复原坐标系。
单独执行带变换的属性计算时，成功后变换可能仍然生效。

## 图像后处理与可视化

沿用上面的 x 轴，再加一条 y 轴得到质量图。图像按 y 行、x 列存放。

```python
from pynbodyext import viz

grid = axis @ Bin1D("y", edges=[-1, 1])
mass_map = grid["mass.sum"]
image = viz.image(mass_map(sim))
assert image.data.tolist() == [[4.0, 5.0]]
```
