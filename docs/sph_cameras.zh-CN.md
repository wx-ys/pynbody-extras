# 用相机测量有限视线上的 SPH 积分

[English](sph_cameras.md) · [相机指南](../pynbodyext/viz/README.zh-CN.md) · [粒子预览](particle_previews.zh-CN.md) · [矢量场](vector_views.zh-CN.md)

使用 `viz.scene(gas).sph(...)` 可以沿每条相机射线，在近、远端点之间直接积分气体粒子的平滑核。
支持正交、透视、全景和等立体角鱼眼相机。同一次观测中的多张图共享求交结果与核积分。

## 核对两个半核

相机覆盖 z = 0 到 2 kpc，两个端点各经过一个粒子中心。
两粒子的平滑长均为 1 kpc，体积均为 1 kpc³，各贡献其中心投影核的一半。
密度积分为 3/π Msol kpc⁻²，质量加权平均温度为 25 K。

```python
import numpy as np
from pynbody.array import SimArray
from pynbodyext import viz

gas = {
    "pos": SimArray([[0, 0, 0], [0, 0, 2000]], "pc"),
    "mass": SimArray([1, 3], "Msol"),
    "rho": SimArray([1, 3], "Msol kpc^-3"),
    "hsml": SimArray([1000, 1000], "pc"),
    "temp": SimArray([10, 30], "K"),
    "vx": SimArray([0, 0], "km s^-1"),
    "vy": SimArray([0, 0], "km s^-1"),
    "vz": SimArray([-5, 15], "km s^-1"),
}
scene = viz.scene(gas).sph(fields=("temp", "vx", "vy", "vz"), smooth="hsml")
cam = viz.Camera((0, 0, 1), (0, 0, 1), (3, 2), 2, (9, 7))
request = (
    viz.view(cam)
    .vector("v", components=("vx", "vy", "vz"))
    .integral("rho", name="column")
    .query("temp.mean@rho", "v.los.mean@rho", "v.los.std@rho")
)
obs = scene.observe(request, batch_size=32)
assert obs.geometry == "sph" and obs.image("column").shape == (7, 9)
np.testing.assert_allclose(obs.image("column").data[3, 4], 3 / np.pi)
np.testing.assert_allclose(obs.image("temp.mean@rho").data[3, 4], 25)
np.testing.assert_allclose(obs.image("v.los.mean@rho").data[3, 4], 10)
np.testing.assert_allclose(obs.image("v.los.std@rho").data[3, 4], np.sqrt(75))
np.testing.assert_allclose(scene.project(cam).data, obs.image("column").data)
```

输入也可以是实时的 pynbody 气体选区。先确定空间与速度参考系，再选取所有可能和射线相交的核。
中心落在探测器边界或深度范围之外的核也可能有贡献。周期位置需显式展开或选取相应镜像，
只有提供的位置会参与计算。访问实时数据可能触发读取或推导。场景会复制所选列并解析宇宙学换算因子。
修改选区、参考系或字段后请重建场景。

每个粒子需要一个 xyz 坐标、非负质量、正密度及正平滑长。平滑长字段默认为 `smooth`。
未附单位的几何量按物理 kpc、Msol 和 Msol kpc⁻³ 解释。几何数据必须有限且无掩码。
单位要附在整列上。其他未附单位的标量场视为无量纲。密度字段 `rho` 始终可用。

## 解释各张图

对每条射线，粒子 i 的有效长度为 `L_i = (m_i / rho_i) integral W_i(s) ds`。
这里使用 pynbody 的归一化三次样条核，支撑半径为 2h。只对落在射线两端点之间的核段积分，
采用与 [Sightline](../pynbodyext/extensions/properties/sightlines.py) 相同的分段高斯求积。
各核可能重叠，因此有效长度之和可以超过相机深度。

| 请求 | 含义 |
| --- | --- |
| `integral("rho")` | 质量乘以截断后的核积分再求和，单位 Msol kpc⁻²。一般标量场的积分为 `f_i L_i` 之和。 |
| `mean("temp", weight="rho")` | `temp_i rho_i L_i` 之和除以 `rho_i L_i` 之和。省略权重时只用 `L_i` 加权。 |
| `weight_integral` | 对应平均值的分母，只计入该字段有效的样本。 |
| `std`、`variance`、`rms`、`skewness` 与百分位数 | 每条射线上粒子值的加权分布。百分位数使用累计权重的逆分布。 |
| `minimum`、`maximum` | 有正有效长度的粒子值的极值。 |

先按各射线的局部相机基底投影矢量分量，再做统计。视向速度正向为远离观测者。
缺测或非有限标量按字段分别排除。矢量需要三个分量都有限。有限负权重会报错。
没有有效样本的射线上，权重积分为零，其他图均为 NaN，包括密度积分。
单独使用 `Sightline` 时，无交点的物种柱密度为零。鱼眼孔径外的像素遵循空射线约定。

每个有效像素采样一条射线。解释面积积分之前需要检查分辨率收敛性，窄核可能落在采样点之间。
测量不使用显示用的最小平滑尺度、粒子抽样或颜色调整。
空间索引按投影支撑尺度对粒子分组，广角观测在单位球上检索方向，并保留包住观测者的核。
候选数过多时会自动缩小每批射线数。仍须预留所选字段、空间索引、输出图和至少一条完整射线所需的内存。

## 交互探索与回放

接着使用前面的场景。预览分辨率的调整保留完整的观测请求。
回放需要同一份实测输入与参考系。

```python
viewer = viz.explore(scene, request, field="column", preview_size=4)
assert viewer.preview().shape == (3, 4)
viewer.rotate(12)
again = viz.replay(viewer.export_recipe(), source=scene)
np.testing.assert_allclose(
    again.observe().image("column").data, viewer.observe().image("column").data
)
viewer.focus((4, 3), depth="1 kpc")
```

聚焦时请显式给出从近端点量起的深度。自动峰值聚焦会保留原有相机并发出警告。
核重叠时没有唯一的顺序分段，因此不支持 `coverage`、`peak_depth`、有序渲染、
`viewer.inspect` 和 `viz.ray_profile`。对于像素 (x, y)，令 `i = x * cam.resolution[1] + y`，
再取 `start, end = cam.rays(i, i + 1)`。把 `start[0]` 和 `end[0]` 作为端点，
在原始气体选区上用相同平滑长字段调用 `Sightline`。

可用 [HDF5Storage](../pynbodyext/viz/README.zh-CN.md) 保存所得的 `Observation`。
相机适配器直接执行测量。为便于用新视角重新观测，另行保存输入身份、字段名、平滑长选项和参考系。
