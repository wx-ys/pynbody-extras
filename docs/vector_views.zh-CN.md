# 随相机转动测量视向速度

[English](vector_views.md) · [可视化指南](../pynbodyext/viz/README.zh-CN.md) · [AREPO 示例](../examples/viz_arepo.py)

在数据源中保留速度的三个笛卡尔分量，用 `View.vector` 一次声明分量顺序。
每次观测都将样本投影到当前相机坐标系，再进行统计。对于磁场等其他矢量，
只要三个分量的单位可以互相换算，也可以使用同一方法。

## 反向观察两个气体单元

下例中，每条射线在两个单元内各穿过 1 kpc。两者的密度比为 1 比 3，
沿 +z 的速度分别为 −1 和 7 km/s。密度加权平均速度为 5 km/s，
总体方差为 12 (km/s)²。

```python
from dataclasses import replace

import numpy as np
from pynbody.array import SimArray
from pynbodyext import viz

gas = viz.VoronoiVolume(
    [[0, 0, -0.5], [0, 0, 0.5]],
    rho=SimArray([1, 3], "Msol kpc^-3"),
    vx=SimArray([3, 3], "km s^-1"),
    vy=SimArray([9000, 9000], "m s^-1"),
    vz=SimArray([-1, 7], "km s^-1"),
)
cam = viz.Camera((0, 0, 0), (0, 0, 1), 1, 2, (6, 4))
request = (
    viz.view(cam)
    .vector("vel", components=("vx", "vy", "vz"))
    .mean("vel.los", weight="rho", name="velocity")
    .std("vel.los", weight="rho", name="sigma")
    .query("vel.horizontal.mean@rho", "vel.vertical.mean@rho", "vel.los.p84@rho")
)
scene = viz.scene(gas)
maps = scene.observe(request)
np.testing.assert_allclose(maps.image("velocity").data, 5)
np.testing.assert_allclose(maps.image("sigma").data, np.sqrt(12))
np.testing.assert_allclose(maps.image("vel.vertical.mean@rho").data, 9)

reverse = viz.Camera(cam.center, -cam.normal, 1, 2, cam.resolution, north=cam.vertical)
other = scene.observe(replace(request, camera=reverse))
np.testing.assert_allclose(other.image("velocity").data, -5)
np.testing.assert_allclose(other.image("sigma").data, np.sqrt(12))
```

在正交投影图上可以用[线积分卷积](line_integral_convolution.zh-CN.md)显示连续走向，也可以用
`viz.panels(maps, fields=["velocity"])["velocity"].vectors("vel.horizontal.mean@rho", "vel.vertical.mean@rho")`
绘制横向速度箭头。若需扣除系统速度，请在观测前对同一物理参考系内的三个输入分量分别扣除。
相机不会添加哈勃流，也不会自动校正速度。

## 三个分量的方向

| 后缀 | 方向 |
| --- | --- |
| `.los` | 从射线近端指向远端。本动速度为正表示远离观测者。 |
| `.horizontal` | 平行射线沿相机右方。径向射线取相机上方与射线方向的叉积，再归一化。 |
| `.vertical` | 平行射线沿相机上方。径向射线取射线方向与局部水平轴的叉积。 |

透视、全景和鱼眼相机在每个像素处使用局部正交归一基。
若射线与相机上方平行或反平行，水平轴取相机右方在切平面上的投影。
这些切向分量具有物理单位。要换算成图像坐标的变化率，还需考虑镜头映射和距离。
鱼眼镜头孔径外像素的覆盖率为零，均值无定义。

## 采样与回放

- 按物理坐标的 x、y、z 顺序提供三个不同的标量列，数组的存储轴顺序可以不同。
  数值统一换算为第一个分量的单位。即使视线平行于坐标轴，也只有三个分量都有限的样本
  才参与矢量测量。单独测量标量列 `vz` 时仍沿用它自身的有效性掩膜。
- 每个有效样本按射线穿过该单元的长度加权。可再乘一个非负标量权重。
  每个矢量在求均值前已完成投影，因此弥散包含分量间协方差的贡献。
  分位数取路径累积分布的广义逆。
- 笛卡尔网格、自适应叶网格和分片常数 Voronoi 场共用同一套统计方法。
  标量权重可以使用 Voronoi 梯度。选中的矢量分量若带有重建梯度会报错。
  权重和 RGB 传递函数均需使用数据源中实际存在的列。
- `request.source_fields` 列出需要的输入列。在时间序列中，`viz.observe_timeline`
  会在每个真实快照的相机姿态下应用同一声明。如需保存地图后继续改变视角，请另存数据源。
- `viz.View.from_dict(request.to_dict())` 可恢复声明。矢量请求使用版本 2。
  纯标量请求保留版本 1 编码和原有签名。`maps.vectors` 返回矢量声明，旧测量返回空元组。
  新保存的矢量观测还可通过 `db.describe(ref)["viz"]["vectors"]` 查看声明。
