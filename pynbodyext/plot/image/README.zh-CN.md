# 绘制二维图像

[English](README.md) · [多图排布](../README.zh-CN.md) · [数值成像](../../imaging/README.zh-CN.md) · [图像约定](REFERENCE.md) · [维护指引](AGENTS.md)

[ImageData](../../imaging/image/data.py) 按 `y` 行、`x` 列排列。带类型的分箱结果可直接用
`bins2d["mass.sum"].image`，自动转置一次，保留几何信息、单位和标签。
普通数组需按图像顺序传入。

```python
import numpy as np
from pynbodyext.imaging.image import ImageData

image = ImageData(np.arange(1., 13.).reshape(3, 4), label="Counts")
artist = image.display.draw(cmap="inferno", log=True, colorbar="bottom")
image.display.contour(ax=artist.axes, levels=[4, 8], colors="white")
np.testing.assert_allclose(artist.get_extent(), (0, 4, 0, 3))
```

首个像素的中心是 `(0.5, 0.5)`。若需将中心设为 `(0, 0)`，在构造这幅图像时
传入 `extent=(-0.5, 3.5, -0.5, 2.5)`，让等值线也使用同一坐标系。
给定显式边界时，`display.draw()` 对等距网格使用 `imshow`，对非等距网格使用 `pcolormesh`。

| 任务 | 实现 |
| --- | --- |
| 绘制图像、等值线或色条 | [显示视图](../../imaging/_display.py)、[绘图对象](display.py)、[色图](cmaps.py) |
| 对比多幅图或添加插图 | [plot.panels.draw](../panels/layout.py) 和[面板示例](../README.zh-CN.md) |
| 合成一幅 RGBA 图像 | [compose.py](compose.py) |
| 平滑或重采样 | [smooth.py](../../imaging/image/smooth.py) |
| 模拟点扩散函数或噪声 | [psf.py](../../imaging/image/psf.py)、[noise.py](../../imaging/image/noise.py) |
| 按信号或信噪比分箱 | [adaptive.py](../../imaging/image/adaptive.py) |
| 分割图像与测量形态 | [segments.py](../../imaging/image/segments.py)、[morphology.py](../../imaging/image/morphology.py)、[isophotes.py](../../imaging/image/isophotes.py) |

通过 `from pynbodyext.plot.image import cmaps` 导入配色工具。用 `cmaps.ColorScheme`
[配置色图与标注颜色](../../../docs/plot_colors.zh-CN.md)，用 `cmaps.cmap_info("sauron")` 查询设计者和来源。

## 注册自定义操作

内置处理操作位于 `image.process`。例如 `image.process.smooth.gaussian(fwhm=2)`
返回新图像。可在进程内[注册自定义操作](../../imaging/image/ops.py)，通过注册名在任何图像上访问。

```python
import numpy as np
from pynbodyext.imaging.image import ImageData, ImageOps

@ImageData.register_ops("background")
class BackgroundOps(ImageOps):
    def subtract(self, level):
        return self.derive(self.data - level, "subtract", {"level": level})

image = ImageData(np.array([[2., 4.], [3., 5.]]))
clean = image.background.subtract(2.)
assert clean.data[0, 0] == 0 and image.data[0, 0] == 2
assert clean.ops[-1].name == "subtract"
```

`ImageData.views()` 列出已注册的视图，`clean.ops` 记录该图已执行的步骤。
更多示例见[图像处理与可视化](../../../docs/first_measurement.zh-CN.md#图像后处理与可视化)。
