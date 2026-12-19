# 二维图像与扩展操作

[绘图](../README.md) · [术语与行为约定](REFERENCE.md) · [维护指引](AGENTS.md)

`ImageData` 接受按 `(y, x)` 排列的二维数组。已有分箱结果时用
`bins2d["mass.sum"].image`，自动转换轴顺序并保留边界、单位和标签。
`image.display.draw()` 会按网格是否等距选择绘图方式。

内置处理操作位于 `image.process`。例如 `image.process.smooth.gaussian(fwhm=2)`
返回新图像。可通过 `ImageData.register_ops` 为项目注册自己的操作，直接用注册名访问。

```python
import numpy as np
from pynbodyext.plot.image import ImageData, ImageOps

@ImageData.register_ops("background")
class BackgroundOps(ImageOps):
    def subtract(self, level):
        return self.derive(self.data - level, "subtract", {"level": level})

image = ImageData(np.array([[2., 4.], [3., 5.]]))
clean = image.background.subtract(2.)
assert clean.data[0, 0] == 0 and image.data[0, 0] == 2
```

注册在当前进程内生效。`ImageData.views()` 列出可用操作，`clean.ops`
记录该图已经执行的步骤。更多示例见[图像处理与可视化](../../../README.md#image-post-processing-and-visualization)。
