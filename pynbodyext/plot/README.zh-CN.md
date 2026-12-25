# Matplotlib 绘图与并合树

[English](README.md) · [包导航](../README.zh-CN.md) · [数值成像](../imaging/README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md)

单幅标量图用 [image.display.draw()](image/README.zh-CN.md) 按像素边界选择绘图方式。
[plot.panels.draw](panels/layout.py) 接收按名称组织的 `ImageData` 标量图和 `RGBImage` 彩色图，可在同一布局中混排。
要通过相机配准或标注三维位置，可把观测结果或瓦片窗口交给 [viz.panels](../viz/README.zh-CN.md)。

要在**同一坐标轴上**对照多个配准后的场，可用
[plot.panels.partition](panels/partition.py) 或 `viz.partition`。
可传入从上往下的区域模板，也可以按 `[y, x]` 顺序提供每个像素的标签。
每层都保留独立的标量绘图对象，色条可用 `bounds=` 或 `cax=` 定位。
[面板指南](../../docs/observation_panels.zh-CN.md) 介绍了两种用法，
[模拟盒示例](../../examples/box_plot.py) 展示了四个场的组合。

用 `fields={"left": "T", "right": "T"}` 可以让同一字段在两个位置分别绘制，
并独立调整各自的绘图对象。网格和分区都支持这种写法。`shared=True` 会把兼容的
标量图像换算到第一个字段的单位后再显示。单位换算使用双精度，避免较大的
`float32` 数值在换算中丢失。若仍然溢出，会明确报错。原始测量值和单位保持不变。
同一色阶组中重复绘制的图像只换算一次。每个面板仍分别贡献有限像素以计算组内
百分位数，自动确定色阶范围时会排除 NaN 和无穷值。

## 对照原图和点扩散函数卷积结果

两幅图共用对数色标和色条。插图沿用原图色标，展示其中一块区域。
可通过 `grid.figure`、`grid.axes`、`panel.ax`、`panel.artist` 和 `child.indicator`
继续调整返回的 Matplotlib 对象。

```python
import numpy as np
from pynbodyext.imaging.image import ImageData
from pynbodyext.plot.panels import draw

y, x = np.mgrid[-40:40, -60:60] + 0.5
column = ImageData(
    np.exp(-(x*x + y*y) / 200), extent=(-6, 6, -4, 4),
    x_units="kpc", y_units="kpc", units="Msol kpc^-2",
)
images = {"raw": column, "blurred": column.psf(fwhm="1 kpc")}
grid = draw(
    images,
    ncols=2, scale_groups=[("raw", "blurred")],
    style={"cmap": "magma", "norm": "log"},
)
panel = grid["raw"]
panel.labels(x="x [kpc]", y="y [kpc]", title="Column density")
panel.ticks(direction="in", top=True, right=True)
panel.scalebar("2 kpc")
panel.aperture("1 kpc")
panel.text("A", at=(0.05, 0.95))
panel.box((-4, -3, -1, 1))
child = panel.inset((1, 3, -1, 1), bounds=(0.62, 0.58, 0.32, 0.36), indicator=True)
grid.colorbars["raw"].set_label("Surface density [Msol / kpc²]")
assert grid.colorbars["raw"] is grid.colorbars["blurred"]
assert child.artist.norm is panel.artist.norm
grid.figure.canvas.draw()
```

## 在已有坐标轴上连接两个圆孔径

左侧面板显示标量图，右侧面板在合成的 RGBA 彩图上放大同一个中心区域。
两个坐标轴都用 kpc，两个圆的实际半径均为 1 kpc，在纸面上显示的大小则不同。

```python
import numpy as np
import matplotlib.pyplot as plt
from pynbodyext.imaging.image import ImageData
from pynbodyext.plot.panels import RGBImage, draw

y, x = np.mgrid[-40:40, -40:40] + 0.5
flux = np.exp(-(x*x + y*y) / 180)
rgba = np.dstack((flux, flux**2, np.sqrt(flux), np.ones_like(flux)))
frame = {"extent": (-4, 4, -4, 4), "x_units": "kpc", "y_units": "kpc"}
fig, (left, right) = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
right.set(xlim=(-2, 2), ylim=(-2, 2))
pair = draw(
    {
        "flux": ImageData(flux, **frame),
        "colour": RGBImage(np.round(255 * rgba).astype(np.uint8), **frame),
    },
    axes={"flux": left, "colour": right}, colorbar=False,
)
first = pair["flux"].aperture("1 kpc", edgecolor="orange")
second = pair["colour"].aperture("1 kpc", edgecolor="orange")
links = pair.connect(first, second, mode="tangent", color="orange", linewidth=1)
pair["colour"].scalebar("1 kpc")
fig.canvas.draw()
```

`connect` 自动为两个圆绘制外公切线，为两个 `box` 矩形连接相向的角点。
两个标记必须位于同一布局的不同坐标轴上。返回的两条连线随重绘更新，
可分别调用 `remove()` 移除。若要连接不同视角下的同一目标，
请先在各个投影中分别定位。参见 [zoom_panels.py](../../examples/zoom_panels.py)。

`RGBImage` 接收均匀采样的 `(ny, nx, 3)` 或 `(ny, nx, 4)` 数组，
支持 `uint8` 或 `[0, 1]` 内的有限浮点数，可用于规则网格、`mosaic` 或 `axes`。
图像直接使用传入的颜色。`styles`、`units`、`scale_groups` 和 `cbar_axes`
只用于标量图。RGB 面板同样可以添加标注，或用 `inset` 放大已有像素。

## 在拼图下方放置共享色条

沿用上面的 `images`。左侧全图跨两行，右侧两图对比同一区域卷积前后的结果。
每组只需指定一次色条位置。宽度大于高度时色条横放。

```python
detail = draw(
    images,
    fields={"main": "raw", "A": "raw", "B": "blurred"},
    mosaic=[["main", "A"], ["main", "B"], ["bar", "bar"]],
    gridspec_kw={"width_ratios": [2, 1], "height_ratios": [1, 1, 0.08]},
    shared=True,
    cbar_axes={"A": "bar"},
    figsize=(11, 6),
)
for key in ("A", "B"):
    detail[key].ax.set(xlim=(-3, 3), ylim=(-2, 2))
assert detail.colorbars["A"] is detail.colorbars["B"]
detail.figure.canvas.draw()
```

[面板指南](../../docs/observation_panels.zh-CN.md)演示了如何在已有画布上预留色条轴。
对齐外边缘的合成星系盘示例见 [panel_mosaic.py](../../examples/panel_mosaic.py)。

| 任务 | 选项 |
| --- | --- |
| 排布面板 | 规则网格用 `ncols`，矩形跨格用 `mosaic`，拼图中用 `"."` 留白。两种布局都可以设置 `figsize` 和 `gridspec_kw`。 |
| 重复展示同一个场或指定坐标轴 | 用 `fields={"left": "raw", "right": "raw"}` 分配不同面板名。已有同一张图中的坐标轴时，用 `axes={"left": ax1, "right": ax2}`，此时省略 `ncols`、`mosaic`、`figsize` 和 `gridspec_kw`。 |
| 对比多种物理量 | [色标分组](panels/scales.py)使用标量面板名。按面板名设置 `styles` 和 `units`，每组指定一次即可。未分组的标量面板使用独立色标。用 `shared=True` 让所有标量面板共用一个色标。共用色标无法证明各图已经空间配准。 |
| 添加注记 | [面板图层](panels/layers.py)中 `text` 的坐标可用 `"axes"` 或 `"figure"` 相对位置、`"data"` 数据坐标、`"pixel"` 像素索引 `(x, y)`。绘制物理圆孔径和比例尺要求两轴使用相同的长度单位。 |
| 放大已有像素 | [inset](panels/insets.py) 接收父图数据坐标下的 `(xmin, xmax, ymin, ymax)`。`bounds` 为相对父坐标轴的 `(左边距, 下边距, 宽度, 高度)`。如需复用同一张图中已有的独立坐标轴，传入 `ax=`。 |
| 重新测量细节 | 正交观测可在同一场景上执行 `detail = scene.observe(request.subview(roi, resolution=(400, 200)))`。再把 `detail=detail` 传给 `viz.panels` 面板的 `inset`。指示框使用父图范围，细节图使用自己的局部坐标。 |

[数值成像层](../imaging/README.zh-CN.md)负责数组、点扩散函数和体渲染。
调整画布尺寸或放大已有像素不会改变科学测量。

## 并合树

给定一棵包含目标子晕的 `SubLinkTree` 或 `StoredTree`，用快照编号和
该快照内的 `SubfindID` 指定根节点。

```python
from pynbodyext.plot.merger_tree import layout_merger_tree, plot_merger_tree

root = (99, 7)
layout = layout_merger_tree(tree, root=root)
print(layout.main_branch)
ax = plot_merger_tree(tree, root=root, labels=True)
```

[并合树布局](merger_tree.py)按叶节点数分配横向宽度，纵坐标保留实际快照间距。
虚线标出跨越一个或多个中间快照的连边。只需要坐标或主分支时，调用 `layout_merger_tree` 即可。
