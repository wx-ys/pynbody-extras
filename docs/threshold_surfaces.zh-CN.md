# 沿射线查找首个致密单元

[English](threshold_surfaces.md) · [可视化指南](../pynbodyext/viz/README.zh-CN.md) · [观测面板](observation_panels.zh-CN.md)

`viz.first_surface` 在每条相机射线上查找物理量有限且达到或超过阈值的第一个单元，
返回以 kpc 为单位的深度图。可用 `color_by` 同时读取该单元的另一个物理量。
例如，即使云团后方还有密度更高的结构，也能看到云团近侧的温度。

## 对照单元入口与密度峰值

```python
import numpy as np
from pynbodyext import viz

gas = viz.grid(
    {"rho": np.array([1.0, 2.0, 9.0])[:, None, None],
     "T": np.array([8000.0, 3000.0, 500.0])[:, None, None]},
    axes=("z", "y", "x"),
    edges=([0, 1, 3, 4], [-1, 1], [-1, 1]),
    units={"rho": "Msol kpc^-3", "T": "K"},
)
camera = viz.Camera((0, 0, 2), (0, 0, 1), 2, 8, (12, 8))
hit = viz.first_surface(gas, camera, threshold="2 Msol kpc^-3", color_by="T")
np.testing.assert_allclose(hit.depth.data, 3)
np.testing.assert_allclose(hit.values.data, 3000)
rgb = hit.rgb(cmap="inferno", scale="log", limits=(100, 10000))
assert rgb.shape == (8, 12, 3)

maps = viz.scene(gas).observe(viz.view(camera).peak_depth("rho"))
np.testing.assert_allclose(maps.image("rho_peak_depth").data, 5.5)
```

近端平面位于 z = −2 kpc。射线先穿过 2 kpc 的空白前景和 1 kpc 的稀薄气体，
在 z = 1 kpc 处进入首个达到阈值的单元。此处温度为 3000 K。
密度最大值出现在最后一个单元，该段中点的深度为 5.5 kpc。

## 测量与显示约定

- `field` 默认为 `"rho"`。裸数阈值采用该场的单位。带兼容单位的字符串或
  SimArray 标量会换算后保存在 `hit.threshold` 中。阈值必须有限。
  物理量缺测的单元会被跳过。
- 深度沿射线从近端量起。若起点已在符合条件的单元内，深度为零。
  径向镜头需要加上 `camera.near` 才得到距观测者的距离。
  未命中的射线与鱼眼孔径外的像素均返回 NaN 深度。
- 入口位于单元边界。计算假设标量场为分片常数，不在相邻单元中心之间插值。
  实测笛卡尔网格、Voronoi 网格与自适应叶网格复用普通观测的有序穿胞算法。
  联合场景只计算气体。所选字段不能带有 Voronoi 重建梯度。
  比较不同视角时，请保留原始生成点和边界条件。
- `batch_size` 限制每批射线数。两幅图共用穿胞结果。
  若省略 `color_by`，则 `hit.values` 为 `None`。
  如果着色字段缺测，仍保留测得的深度，也不会从后方单元补取颜色。
- 正交相机可使用 `hit.rgb()` 调用 `viz.surface_rgb` 着色。指定 `color_by` 后，
  默认使用 viridis 色表，显示范围取有效样本的第 1 和第 99 百分位数。
  比较不同视图时应固定范围。缺少颜色或深度的像素呈黑色。
  省略 `color_by` 时可尝试 `hit.rgb(color=(0.3, 0.7, 1.0), ambient=0.4)`。
  可选的 `backend="gpu"` 只影响着色。所有相机都能保留深度和取样值供定量分析。
