# Draw a two-dimensional image

[简体中文](README.zh-CN.md) · [Panels](../README.md) · [Numerical imaging](../../imaging/README.md) · [Image contracts](REFERENCE.md) · [Maintenance](AGENTS.md)

[ImageData](../../imaging/image/data.py) uses row `y`, column `x`. For a typed bin
result, use `bins2d["mass.sum"].image` to transpose once and retain its geometry,
units and labels. For plain arrays supply the values in image order.

```python
import numpy as np
from pynbodyext.imaging.image import ImageData

image = ImageData(np.arange(1., 13.).reshape(3, 4), label="Counts")
artist = image.display.draw(cmap="inferno", log=True, colorbar="bottom")
image.display.contour(ax=artist.axes, levels=[4, 8], colors="white")
np.testing.assert_allclose(artist.get_extent(), (0, 4, 0, 3))
```

Here the first pixel is centred at `(0.5, 0.5)`. To centre it at `(0, 0)`, set
`extent=(-0.5, 3.5, -0.5, 2.5)` when constructing this image so the contours
use the same frame. With explicit edges, `display.draw()` uses `imshow` for
uniform spacing and `pcolormesh` for uneven spacing.

| Task | Implementation |
| --- | --- |
| Draw an image, contour or colour bar | [Display view](../../imaging/_display.py), [artists](display.py), [colour maps](cmaps.py) |
| Compare panels or add an inset | [plot.panels.draw](../panels/layout.py) and [panel examples](../README.md) |
| Combine maps into one RGBA image | [compose.py](compose.py) |
| Smooth or resample a map | [smooth.py](../../imaging/image/smooth.py) |
| Model the point-spread function or noise | [psf.py](../../imaging/image/psf.py), [noise.py](../../imaging/image/noise.py) |
| Bin by signal or signal-to-noise ratio | [adaptive.py](../../imaging/image/adaptive.py) |
| Segment an image and measure structure | [segments.py](../../imaging/image/segments.py), [morphology.py](../../imaging/image/morphology.py), [isophotes.py](../../imaging/image/isophotes.py) |

Use `from pynbodyext.plot.image import cmaps` to [configure colours](../../../docs/plot_colors.md)
with `cmaps.ColorScheme` or check credits with `cmaps.cmap_info("sauron")`.

## Register a custom operation

Built-in processing is grouped under `image.process`. For example,
`image.process.smooth.gaussian(fwhm=2)` returns a new image.
[Register an operation](../../imaging/image/ops.py) once per process to
access it by name on any image.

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

`ImageData.views()` lists registered views. `clean.ops` records the steps applied
to this image. See the [image examples](../../../docs/first_measurement.md#image-post-processing-and-visualization).
