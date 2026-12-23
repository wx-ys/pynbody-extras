# Two-dimensional images and custom operations

[中文](README.zh-CN.md) · [Plotting](../README.md) · [Image contracts](REFERENCE.md) · [Maintenance](AGENTS.md)

[ImageData](data.py) expects a two-dimensional array in `(y, x)` order.
For a binned map, use `bins2d["mass.sum"].image` to transpose the axes and
retain edges, units and labels. `image.display.draw()` chooses a drawing
method based on the grid spacing.

[Choose colour maps and annotation colours](../../../docs/plot_colors.md) with
`cmaps.ColorScheme`. Use `cmaps.cmap_info("sauron")` to look up a map's credits.

| Task | Implementation |
| --- | --- |
| Draw an image or contour and set its colour scale | [display.py](display.py), [cmaps.py](cmaps.py) |
| Smooth, resample or combine images | [smooth.py](smooth.py), [compose.py](compose.py) |
| Model the point-spread function or noise | [psf.py](psf.py), [noise.py](noise.py) |
| Bin by signal or signal-to-noise ratio | [adaptive.py](adaptive.py) |
| Segment an image and measure structure | [segments.py](segments.py), [morphology.py](morphology.py), [isophotes.py](isophotes.py) |

Built-in processing lives under `image.process`. For example,
`image.process.smooth.gaussian(fwhm=2)` returns a new image.
[Register an operation](ops.py) to access it by name on any image in the process.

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

`ImageData.views()` lists registered views. `clean.ops` records the steps
applied to this image. See the [image examples](../../../README.md#image-post-processing-and-visualization).
