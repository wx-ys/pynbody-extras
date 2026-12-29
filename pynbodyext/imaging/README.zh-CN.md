# 从数值场到图像

[English](README.md) · [包导航](../README.zh-CN.md) · [绘图](../plot/README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md)

已有测量数组或脱离模拟的体数据时，可直接使用 `pynbodyext.imaging`。选择粒子、绑定计算器，
或沿同一批射线测量多个场时，从 [viz](../viz/README.zh-CN.md) 开始。
标量图使用 [ImageData](image/data.py)。用 `image.data[y, x]` 读取数值，
保留图像对象以便查询分箱边界、坐标轴和物理量的单位、标签与处理历史。

| 输入 | 获取图像 |
| --- | --- |
| 二维[分箱结果](../calculate/bins/README.zh-CN.md) | `bins["mass.sum"].image` 将带类型的网格转置一次。非空间轴可以表示温度等物理量。 |
| 仍与粒子关联的等距空间分箱结果 | `bins.sph_render(wrap=False)["mass.density"].image` 使用选中的粒子及其平滑核。按计算域设置周期环绕。二维 SPH 投影不按相机深度截断。 |
| 按行、列排列的数组 | 先 `from pynbodyext.imaging.image import ImageData`，再用 `ImageData(array, extent=(xmin, xmax, ymin, ymax))`。非等距网格传入 `x_edges` 和 `y_edges`。 |
| 笛卡尔或 Voronoi 体数据 | 指定[相机](../util/camera.py)、场和统计量。多个输出可用 `viz.scene(volume).observe(request)`，保留观测结果以便按相机配准。 |

## 用已知穿行长度计算柱密度

这台正交相机覆盖 4 × 2 kpc，采样 8 × 4 个像素。每条射线在两个单元内各穿行 1 kpc，
每个像素的柱密度都是每平方千秒差距 5 个太阳质量。点扩散函数卷积生成一幅新图。

```python
import numpy as np
from pynbody.array import SimArray
from pynbodyext.imaging.volume import Camera, VoronoiVolume

gas = VoronoiVolume(
    [[0, 0, -0.5], [0, 0, 0.5]],
    rho=SimArray([2.0, 3.0], "Msol kpc^-3"),
)
camera = Camera((0, 0, 0), (0, 0, 1), (4, 2), 2, (8, 4))
column = gas.project(camera, field="rho", statistic="integral")
assert column.data.shape == (4, 8)
np.testing.assert_allclose(column.data, 5.0)
np.testing.assert_allclose(column.pixel_size, (0.5, 0.5))
blurred = column.psf(fwhm="1 kpc")
```

相机分辨率按 `(nx, ny)` 传入，数组形状按 `(ny, nx)` 排列，像素尺寸按 `(dy, dx)` 排列。
探测器采样间距与出图 DPI 无关。非等距网格需逐个查看边界。
没有边界时，像素中心为 `i + 0.5`，绘制范围为 `[0, nx] × [0, ny]`。

## 二维光度分解

用 `image.post.decompose(model="bulge+disk", psf=kernel, variance=var)` 拟合
线性图像。质量图可用 `image.post.decompose(model="disk", kind="mass")`。
用 `result.model`、`result.residual`、`result.band.aperture_ratios` 和
`result.flags` 核对足迹内的成分占比。见[测量指南](../../docs/photometric_decomposition.zh-CN.md)。

## 椭圆等光度线

在线性亮度图上运行 `fit = image.fit_isophotes([10, 15, 20], sma0=15)`，
由 C++ 扩展拟合并返回 `IsophoteList`。用 `fit.sma`、`fit.ellipticity`、
`fit.pa` 和 `fit.intensity` 读取整列数组。距离使用 x 轴单位，角度使用弧度。
每个 `fit[i]` 都是一个 `Isophote`，同名属性给出单环的测量值。
若 `fit.valid.any()` 为真，用 `ring = fit[fit.valid].get_closest(15)`
选出最接近目标半径的有效环，再用 `ring.plot(ax, color="orange")` 将它叠加在原图上。

接近圆形时，方位角本身难以约束。比较多个环时可同时查看
`eps * cos(2 * pa)` 和 `eps * sin(2 * pa)`。第 4 版 Post 支持
`method="auto"`、`"classic"` 或 `"simultaneous"`，以及 `sampling="polar"` 或
`"eccentric"`。`int_err` 与计入几何拟合影响的均值误差 `int_err_fit` 都考虑了共享像素。
[拟合指南](../../docs/isophotes.zh-CN.md) 介绍噪声假设、孔径求和、掩码、固定几何与配方回放。
用 `image.isophote(threshold)` 可测量单个亮度选区的面积与几何矩。

## 速度场椭圆

在平均视向速度图上调用 `fit = image.kinemetry([2, 4, 6])`。
检查 `fit.valid` 和 `fit.q_at_bound` 后，再解读退行侧角度 `fit.pa_deg`、
轴比 `fit.q`、旋转振幅 `fit.k1` 与 `fit.k5_over_k1`。
参见 [Kinemetry](../../docs/kinemetry.zh-CN.md) 中的 IFU 示例、探测器误差、投影配方与角度约定。

## 缺失像素与物理尺度

请给整个数组指定一个单位。`ImageData`、`as_image` 和 `viz.image` 都会保留
该单位和快照中的换算因子。指定目标单位时会换算数值，显式给出的坐标轴边界
也遵循这条规则。对已脱离快照的数组，可以在构建图像时补上缺失的宇宙学因子。

```python
from pynbody.array import SimArray
from pynbodyext.imaging.image import ImageData

mass = SimArray([[1.0, 2.0], [3.0, 4.0]], "Msol h^-1")
image = ImageData(mass, units="Msol", conversion_context={"h": 0.5})
assert image.isophote("4 Msol")["area"] == 3
```

`ImageData` 和 `as_image` 可能与无掩码输入共享内存。要复制原始数组或指定其
轴顺序，可以用 `viz.image`。带有分箱信息的字段请保持原有顺序，适配器会处理转置。

`ImageData.from_bins(grid, "mass.sum", units="kg", x_units="pc")` 会换算带单位的
质量和 x 轴边界。目标单位不相容时会报错。无单位的纯数值仍可以直接添加单位标签。
使用 `with_data` 或 `ImageOps.derive` 替换数据时，单位和掩码应附在整个数组上。
单独为某个像素设置单位或掩码会报错。

NumPy 掩码数组用 `True` 表示缺失样本，`ImageData`、`as_image` 和
`viz.image` 都会把这些像素标记为 NaN。导入数组时，`viz.image(data, mask=bad)`
同样会排除 `bad` 为真的像素。图像处理与形态测量中的 `image.gini(mask=galaxy)`
和 `image.smooth(sigma=1, mask=galaxy)` 则**选中**为真的像素。
若需选择全部有效像素，可用 `galaxy = ~bad`。

若两轴分别使用物理坐标和共动坐标，请提供图像对应时刻的换算参数，例如
`conversion_context={"a": 0.4, "h": 0.8}`。M20 会据此统一两轴的单位。
用物理单位指定点扩散函数宽度时，各轴都要等距采样，换用其他长度单位不会改变这项要求。

## 后续操作

- [图像操作](../plot/image/README.zh-CN.md)涵盖平滑、噪声、自适应分箱、形态测量与自定义操作。`image.display.normalize()` 也可在不加载 Matplotlib 的情况下执行。
- [体渲染](../../docs/volume_rendering.zh-CN.md)、[时间序列](../../docs/evolving_volumes.zh-CN.md)与[恒星发光](../../docs/conservative_starlight.zh-CN.md)介绍有序传输和线性颜色通道。传递函数中指定颜色名会调用 Matplotlib 查询颜色，已保存的 RGB 三元组可直接进行数值回放。
- 用 `column.display.draw()` 或 `plot.panels.draw` [绘制图形](../plot/README.zh-CN.md)。绘图包和数值包导出同一个 `ImageData` 类。直接导入内部数值模块时，请使用 `imaging.image` 和 `imaging.volume` 下的新路径。
