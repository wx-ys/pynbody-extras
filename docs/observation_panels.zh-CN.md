# 对照实测图像并检查单条视线

[English](observation_panels.md) · [可视化指南](../pynbodyext/viz/README.zh-CN.md) · [探测器物理](volume_rendering.zh-CN.md)

`viz.panels` 绘制已测得的标量图以及 RGB 或 RGBA 图像。通过返回的 `PanelGrid` 可访问画布，也可用面板 ID 取得对应的 `Panel`。选择已有字段、修改配色或叠加标注都不会改变观测结果和计算签名。查询射线需要原始实测体数据，只追踪选中的视线。

## 绘制旋转盘并检查一列气体

合成示例采用 kpc 坐标，正交相机沿 +z 方向观察。两幅图分别表示密度沿视线的积分和密度加权平均温度。两个屏幕速度分量使用相同的密度权重。第三个坐标轴显示射线经过各单元时线段中点的局部密度。断言将其与原始三维数组对照。

```python
import numpy as np
import matplotlib.pyplot as plt
from pynbodyext import viz

shape = (40, 32, 16)
edges = tuple(np.arange(n + 1) - n / 2 for n in shape)
x, y, z = np.indices(shape) + 0.5 - np.array(shape)[:, None, None, None] / 2
rho = 1e7 * np.exp(-(x*x + y*y) / 90 - z*z / 8)
gas = viz.grid(
    {"rho": rho, "T": 1e4 + 300*z*z + 20*x*x, "vx": -6*y, "vy": 6*x},
    axes=("x", "y", "z"),
    edges=edges,
    units={"rho": "Msol kpc^-3", "T": "K", "vx": "km s^-1", "vy": "km s^-1"},
)
cam = viz.Camera((0, 0, 0), (0, 0, 1), (40, 32), 16, (40, 32), north=(0, 1, 0))
request = viz.view(cam).integral("rho", name="column")
for field in ("T", "vx", "vy"):
    request = request.mean(field, weight="rho", name=field)
obs = viz.scene(gas).observe(request)

fig, (a, b, trace) = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
grid = viz.panels(
    obs,
    fields=["column", "T"],
    axes={"column": a, "T": b},
    styles={"column": {"cmap": "magma", "norm": "log"}, "T": "viridis"},
)
column = grid["column"]
bar = column.scalebar("5 kpc", frameon=True)
bar.patch.set_facecolor("#202637")
column.text("z = 0")
column.aperture("7 kpc", linestyle="--")
column.vectors("vx", "vy", step=4)
grid["T"].contour("column", levels=[1e7], colors="white")
a.set_title("Gas surface density")
b.set_title("Density-weighted temperature")
link = grid.link_ray(gas, field="rho", pixel=(25, 17), ax=trace)
np.testing.assert_allclose(link.profile.samples["rho"], rho[25, 17, :])
fig.canvas.draw()
```

用 `fig.savefig("disc.png", dpi=160)` 保存静态图。使用交互式 Matplotlib 后端时，保留 `link` 引用，添加图层后调用 `plt.show()`。左键单击任一地图即可更新标记和剖面。无图形界面时，`link.select((x, y))` 可以执行相同的查询并返回 `RayProfile`。其中 `samples` 为中点采样，`cell_values` 为原始单元值。请使用生成观测时的实测体数据和参考系。单凭图像无法验证传入的体数据与原始数据相同。

## 标出目标并显示投影流场

以下代码接着旋转盘示例运行。断开联动后，最后一次查询的剖面仍然可见。

```python
column.particles([[3, 2, 1], [-5, -3, 0]], s=12, color="cyan")
column.halos([[-5, -3, 0]], [1.4], edgecolor="cyan")
grid["T"].streamlines("vx", "vy", density=0.45, linewidth=0.6)
fig.canvas.draw()
link.disconnect()
```

- `text` 默认使用坐标轴内的相对坐标。`aperture` 接收探测器上的圆心和半径。`aperture` 与 `scalebar` 中的裸数值沿用图像坐标轴单位。两轴必须有明确的边界，并采用相同的物理长度单位。
- `particles` 和 `halos` 接收形状为 `(n, 3)` 的三维世界坐标。每个晕对应一个半径。位置和晕半径的裸数值以 kpc 为单位。只绘制中心落在相机深度范围内及当前可见矩形内的目标。周期副本需显式提供。
- `vectors(u, v)` 和 `streamlines(u, v)` 接收屏幕分量。若再传入第三个字段，则将三个笛卡尔分量投影到相机的水平轴和竖直轴。速度或磁场图应具有对齐的网格、相同的权重和有效样本。分量值统一到第一分量的单位。箭头间隔以像素计。流线要求均匀网格，并描述二维投影场，不能据此推断单个气体元的运动轨迹。
- 物理图层和矢量叠加要求正交几何。广角探测器也能使用文字、已对齐的等值线和射线查询。若输入为按名称组织的 `ImageData`，显示三维目标或查询射线时需传入 `camera=cam`。适配器检查边界和单位，原始朝向和原点由调用者保证。对 `Observation` 使用其记录的相机。
- 可通过 `grid.axes[name]` 或 `grid[name].artist` 调整 Matplotlib 对象。不等宽分箱自动选用 `pcolormesh`。

## 左侧放一张大图，右侧放两张局部图

沿用旋转盘示例的 `obs`。在 `mosaic` 中重复 `"main"` 让主图跨两行。
在 `fields` 中把三个面板 ID 都映射到 `"column"`，就能为同一字段分别设置显示范围。
右侧两幅图放大已有像素，无需重新追踪射线。

```python
maps = viz.panels(
    obs,
    fields={"main": "column", "A": "column", "B": "column"},
    mosaic=[["main", "A"], ["main", "B"], ["bar", "bar"]],
    gridspec_kw={"width_ratios": [2, 1], "height_ratios": [1, 1, 0.07]},
    figsize=(11, 7),
    shared=True,
    cbar_axes={"main": "bar"},
    style={"cmap": "magma", "norm": "log"},
)
for name, bounds in {"A": (2, 12, -4, 4), "B": (-12, -2, -4, 4)}.items():
    maps["main"].box(bounds)
    maps[name].ax.set(xlim=bounds[:2], ylim=bounds[2:])
assert set(maps.axes) == {"main", "A", "B"}
assert maps.colorbars["A"] is maps.colorbars["main"]
assert maps.colorbars["B"].orientation == "horizontal"
maps.figure.canvas.draw()
```

[`plot.panels.draw`](../pynbodyext/plot/README.zh-CN.md) 支持相同的布局参数。
三种布局选一种即可。规则网格用 `ncols`，跨格拼图用 `mosaic`，已有 Matplotlib 坐标轴用 `axes`。

- 每个重复的 ID 必须填满一个矩形。用 `"."` 留白。单字符 ID 可以用 `"AB;AC"` 或 `"AB\nAC"`
  表示两行。布局中的名称应与选中的面板 ID 和具名色条一一对应。省略 `fields` 时选中全部可用图像。
- 两种自动布局都接受 `figsize` 和 `gridspec_kw`。后者控制列宽比、行高比及间距 `wspace`、`hspace`。
  设置 `left`、`right`、`top`、`bottom` 中任一外边距时，布局从自动约束切换为手动边距。
  图像保持坐标等比例。要精确对齐上下边缘，主图高度应包含两幅局部图之间的间距，
  见 [panel_mosaic.py](../examples/panel_mosaic.py)。
- `cbar_axes` 用组内任一面板 ID 指定色条位置。每个色标组可指定一个独立位置，省略的组自动放置色条。
  宽度大于高度时色条横放，其余情况竖放。通过 `maps.colorbars["main"].ax` 访问色条轴。
  手动设置外边距且同组面板不相邻时，建议给该组预留独立槽位，避免自动色条遮住其他图像。
  若要关闭色条，省略 `cbar_axes` 并传入 `colorbar=False`。

自行排布时，可直接传入同一张图中的独立色条轴。色条轴的 x、y 坐标范围都应独立。

```python
fig, (image_ax, cax) = plt.subplots(1, 2, width_ratios=(20, 1), layout="constrained")
custom = viz.panels(
    obs, fields=["column"], axes={"column": image_ax}, cbar_axes={"column": cax},
)
assert custom.colorbars["column"].ax is cax
```

也可传入 `axes={"column": image_ax, "bar": cax}` 和 `cbar_axes={"column": "bar"}`。
使用 `axes` 时，在创建 Matplotlib 画布时设置尺寸和间距。

## 连接标量图与 RGB 局部放大图

下面用同一个合成星系盘生成面密度图和彩色图。右侧面板放大中心 8 kpc 的区域。
两个方框在探测器坐标中标出同一块边长为 6 kpc 的正方形。

```python
import numpy as np
from pynbodyext import viz

sky_y, sky_x = np.mgrid[-32:32, -32:32] + 0.5
light = np.exp(-(sky_x / 13)**2 - (sky_y / 8)**2)
rgb = np.dstack((light, light**2, np.sqrt(light)))
geometry = {"extent": (-8, 8, -8, 8), "x_units": "kpc", "y_units": "kpc"}
zoom = viz.panels(
    {
        "wide": viz.ImageData(100 * light, units="Msol pc^-2", **geometry),
        "detail": viz.RGBImage(rgb, **geometry),
    },
    mosaic=[["wide", "detail"], ["bar", "."]],
    gridspec_kw={"height_ratios": [1, 0.06]},
    styles={"wide": "magma"}, cbar_axes={"wide": "bar"}, figsize=(9, 5),
)
zoom["detail"].ax.set(xlim=(-4, 4), ylim=(-4, 4))
zoom["detail"].contour("wide", levels=[60], colors="white", linewidths=0.8)
roi = (-3, 3, -3, 3)
outer = zoom["wide"].box(roi, edgecolor="deepskyblue")
inner = zoom["detail"].box(roi, edgecolor="deepskyblue")
lines = zoom.connect(outer, inner, color="deepskyblue", linewidth=1)
assert len(lines) == 2 and set(zoom.colorbars) == {"wide"}
zoom.figure.canvas.draw()
```

`viz.RGBImage` 接收均匀网格上已确定的显示颜色。数组形状为 `(ny, nx, 3)` 或
`(ny, nx, 4)`，各通道（包括透明度）使用 `uint8` 或 `[0, 1]` 内的有限浮点数。
使用共动坐标时，随轴单位一起传入快照的 `conversion_context`。RGB 面板支持文字、
比例尺和 `inset` 局部放大。白色等值线取自对齐的标量图。只有标量图参与色标拟合并显示色条。`styles`、`units`、
`scale_groups` 和 `cbar_axes` 中只填写标量面板的 ID。`shared=True` 也只作用于标量图。

`grid.connect(first, second)` 接收同一布局中两个不同坐标轴上的标记。
传入两个方框时自动连接相向的角点（`mode="corners"`），传入两个 `aperture` 圆时
自动绘制两条外公切线（`mode="tangent"`）。重绘画布时连线会跟随标记。
可传入 Matplotlib `ConnectionPatch` 的选项，例如用 `arrowstyle="->"` 添加箭头。
对返回的两个绘图对象分别调用 `line.remove()` 即可移除连线。

两个标记的对应关系由绘图者指定。若面板采用不同视角，需要在各自的探测器坐标中确定标记范围。
连线本身无法证明两幅图已经空间配准。只有选中的图像都来自同一相机时才传入统一的 `camera=`。
在[六面板放大示例](../examples/zoom_panels.py)中，前五幅图使用模拟盒坐标，
中心星系的正面图使用以 kpc 为单位的局部坐标。直接裁剪星系群图像会保留原来的视角。

## 在同一视场分区显示多个物理量

`mosaic` 排布独立坐标轴，`viz.partition` 在同一个坐标轴上为每个像素指定显示的标量场。
下面在中心显示温度，外围显示气体面密度。两个图层都复用前面旋转盘的观测结果，
改变分区边界不会改动实测数组。

```python
fields = {"G": "column", "T": "T"}
styles = {"G": {"cmap": "magma", "norm": "log"}, "T": "viridis"}
view = viz.partition(
    obs, fields=fields, styles=styles, figsize=(8, 6),
    regions=["GGGG", "GTTG", "GTTG", "GGGG"],
)
view.labels(x="x [kpc]", y="y [kpc]")
view.ticks(direction="in")
view.text("Gas surface density")
view.scalebar("5 kpc")
view.colorbar("T", bounds=(.32, .29, .36, .02), label="Temperature [K]")
assert view.colorbars["T"].mappable is view.artists["T"]
assert view["G"].ax is view.ax
view.figure.canvas.draw()
```

`regions` 按从上到下的顺序读入模板。多字符 ID 可用矩形表格，例如
`[["gas", "gas"], ["gas", "temperature"]]`。同一 ID 可以分布在多个不相连的区域。
每格至少覆盖一个探测器像素。模板 ID 应与所选图层一一对应。
用 `fields` 将图层 ID 映射到字段名，同一个字段可以提供给多个图层。

曲线边界可改用 `labels`，与 `regions` 二选一。标签数组每个像素对应一个 ID，
沿用原图的 `[y, x]` 顺序，常规探测器的第零行在底部。直接传入数组，无需翻转或转置。
下面用 [`plot.panels.partition`](../pynbodyext/plot/README.zh-CN.md) 在已有的 Matplotlib
坐标轴上显示同一组测量结果，并为色条预留独立坐标轴。

```python
from pynbodyext.plot import panels

images = {key: obs.image(field) for key, field in fields.items()}
xx = images["T"].x_centers[None, :]
yy = images["T"].y_centers[:, None]
ids = np.where(xx**2 + yy**2 <= 7**2, "T", "G")
fig, (ax, cax) = plt.subplots(1, 2, width_ratios=(20, 1), layout="constrained")
circle = panels.partition(images, labels=ids, styles=styles, ax=ax)
circle.aperture("7 kpc")
circle.colorbar("G", cax=cax, location="right", label=r"$\Sigma_{\rm gas}\ [M_\odot\,\mathrm{kpc}^{-2}]$")
np.testing.assert_array_equal(circle.artists["T"].get_alpha(), ids == "T")
```

- 图像应均匀采样、形状相同，且换算单位后像素边界对齐。直接传入图像时，需保证原点和朝向一致。
  `viz.partition` 保留观测记录的相机，可用 `view["G"].particles(...)` 等方法叠加世界坐标中的目标。
  为已配准的独立图像传入相机时用 `camera=cam`。
- 新建画布时可传 `figsize`，已有单个坐标轴时可改传 `ax`。显示坐标沿用第一个选中图层的坐标系。
- 色标沿用 `viz.panels` 的设置，在应用掩膜前按完整字段拟合。改变边界不会改变色限。
  仅对可直接比较的物理量使用 `shared=True` 或 `scale_groups`。
- 用 `view.box`、`view.aperture` 和 `view.inset` 标注或放大整幅分区图。
  局部放大图保留所有图层的掩膜及色标。通过 `view[key]` 取得单层 `Panel`，
  通过 `view.artists[key]` 访问对应的 Matplotlib 绘图对象。

[box_plot.py](../examples/box_plot.py) 展示四个物理量及各自的内嵌色条，
[partition_layouts.py](../examples/partition_layouts.py) 用相同的图像绘制三种分区。

## 在面板内放置色条

每个分区图层可调用一次 `view.colorbar(key, ...)`。普通面板直接调用 `panel.colorbar(...)`。
色条沿用所选绘图对象的配色和归一化。普通面板网格可用 `colorbar=False` 关闭自动色条。

```python
temperature = viz.panels(obs, fields=["T"], colorbar=False)["T"]
bar = temperature.colorbar(
    bounds=(.15, .85, .7, .025), location="bottom", label="Temperature [K]",
)
bar.ax.tick_params(labelsize=8)
assert bar.mappable is temperature.artist
```

`bounds=(left, bottom, width, height)` 给出相对于父坐标轴的左边距、下边距、宽度和高度。
也可以改传 `cax=`，使用同一画布内的专用坐标轴，其 x、y 坐标范围都应独立。
`location` 指定刻度和标签的位置。水平色条可选 `"top"`（默认）或 `"bottom"`，
竖直色条可选 `"left"` 或 `"right"`。`ticks`、`extend` 等选项会传给 Matplotlib。
若已有 `ax.imshow` 返回的标量绘图对象，可直接使用
`panels.colorbar(artist, bounds=(.1, .1, .4, .02))`。

## 在统一单位下比较字段

对可直接比较的物理量使用同一种样式并指定 `shared=True`。未指定 `unit` 时，沿用第一张标量图的单位。共享色条按所有显示的标量字段转换后的数值确定范围。对数归一化在自动确定上下限时只取有限正数。缺失单位与显式单位不能混用。

```python
a = viz.ImageData(np.array([[10., 20.], [40., 30.]]), units="km s^-1")
b = viz.ImageData(np.array([[15000., 35000.], [25000., 50000.]]), units="m s^-1")
comparison = viz.panels(
    {"early": a, "late": b},
    shared=True,
    unit="km s^-1",
    style={"cmap": "viridis", "norm": "log"},
)
assert comparison["early"].artist.norm is comparison["late"].artist.norm
np.testing.assert_allclose(comparison["late"].image.data[0, 0], 15.)
```

## 分组排图并对照原图放大和局部重测

用不同的面板 ID 可以把同一个字段画两次。下面两个面板共享一根色条。在 `styles` 或 `units`
中指定任一成员，设置就对整组生效。组内设置冲突或分组重叠会在绘图前报错。没有分组的面板各用一套色标。
[两期星系盘示例](../examples/imaging_panels.py)演示如何将数组包装为 `ImageData` 后直接绘图。

```python
pair = viz.panels(
    obs, fields={"crop": "column", "fine": "column"},
    scale_groups=[("crop", "fine")], styles={"crop": {"norm": "log"}},
)
assert pair.colorbars["crop"] is pair.colorbars["fine"]
pair.colorbars["crop"].set_label("Column density")
roi = (2, 10, -6, 2)
for key in ("crop", "fine"):
    p = pair[key]
    p.labels(x="x [kpc]", y="y [kpc]")
    p.ticks(direction="in", top=True, right=True)
    p.scalebar("5 kpc")
    p.aperture("1 kpc", center=(0, 0))
    p.box((-8, -4, -6, -2), edgecolor="cyan")

placement = (.04, .62, .34, .34)
crop = pair["crop"].inset(roi, bounds=placement, indicator=True)
detail = viz.scene(gas).observe(request.subview(roi, resolution=(80, 80)))
fine = pair["fine"].inset(roi, bounds=placement, detail=detail, indicator=True)
assert fine.image.shape == (80, 80)
```

原图放大保留 1 kpc 的像素间距。新探测器在相同的 8 kpc 见方区域内每 100 pc 采样一次。
提高采样密度无法恢复源网格以下的结构。请保证两次观测来自同一数据源和坐标系。
适配层会检查测量定义、相机朝向、深度和覆盖范围，单凭离线观测结果无法确认数据源身份。

`bounds` 按父坐标轴的比例指定左边距、底边距、宽和高。已有独立坐标轴时改传 `ax=`。
用 `fine.indicator` 取得方框与连线。新探测器按区域中心定义局部坐标，标记框仍使用父图坐标。
`subview` 仅支持正交相机，裸长度按 kpc 解释。文字标注支持 `coords="axes"`、`"figure"`、
`"data"` 和 `"pixel"`。像素索引用整数 `(x, y)`，无显式边界时像素中心在
`(x + 0.5, y + 0.5)`。要恢复旧版单图显示坐标，可给 `image.display.imshow` 传
`extent=(-0.5, nx-0.5, -0.5, ny-0.5)`。

## 从裁剪预览定位到完整探测器

继续使用示例中的 `gas` 和 `request`。HDF5 切片按行、列排列。抽样预览保留完整探测器几何。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    path = Path(folder) / "maps.h5"
    viz.write_tiles(path, gas, request, tile_shape=(8, 8))
    window = viz.read_tiles(
        path, fields=["column"], region=(slice(6, 23), slice(9, 33)), level=1
    )
preview = viz.panels(window, style={"cmap": "inferno", "norm": "log"})
probe = preview.link_ray(gas, field="rho", pixel=(3, 2))
assert probe.detector_pixel == (15, 10)
np.testing.assert_allclose(probe.profile.samples["rho"], rho[15, 10, :])
probe.disconnect()
```

第一级预览每隔两个像素取样，每个显示块使用左下角的样本。`probe.pixel` 是局部显示索引，`probe.detector_pixel` 对应完整分辨率的射线。十字标记位于实际采样像素的中心。定量分析应读取第零级或使用原始测量结果。若选中的窗口只含线性渲染波段，`panels` 会逐个绘制这些波段。
