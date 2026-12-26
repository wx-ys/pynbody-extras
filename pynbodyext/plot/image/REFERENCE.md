# Image contracts

[简体中文](REFERENCE.zh-CN.md) · [Examples](README.md) · [Maintenance](AGENTS.md) · [Shared vocabulary](../../../CONTEXT.md)

## Array and detector geometry

[ImageData](../../imaging/image/data.py) carries a scalar two-dimensional array.
`pynbodyext.imaging.image` and `pynbodyext.plot.image` expose the same class.
Start with [numerical imaging](../../imaging/README.md) to measure pixels without
loading Matplotlib. [Figure layout](../README.md) consumes the measured values.

| Quantity | Convention |
| --- | --- |
| Array | Shape `(ny, nx)`, indexed by `data[y, x]`. A camera resolution or detector pixel is ordered `(x, y)`. |
| Grid | `x_edges` and `y_edges` have lengths `nx + 1` and `ny + 1`. Both are required for explicit edges. Logarithmic, quantile and other uneven edges are supported. |
| Extent | `(xmin, xmax, ymin, ymax)` alone defines evenly spaced edges. Given edges determine the extent. An additional extent must agree with them. |
| Spacing | `pixel_size` returns `(dy, dx)` for uniform axes. On an uneven grid read individual widths from the edges. |
| Metadata | `x_label`, `y_label`, `x_units` and `y_units` describe the axes. `label` and `units` describe the values. `conversion_context` supplies factors such as `a` and `h` for unit conversions. |

Without edges, `image.extent` stays `None`. Raster and mesh artists cover
`[0, nx] × [0, ny]`. Contours and pixel annotations use centres `i + 0.5`.
This shifts the standalone image by half a pixel relative to the previous
Matplotlib default. To recover the old centres throughout the image, construct
it with `extent=(-0.5, nx-0.5, -0.5, ny-0.5)`. Passing `extent` to
`display.imshow` affects only that artist.

### Bin orientation

A typed `BinsArray` has a grid in `(x, y)` order. `ImageData.from_bins(bins2d,
"mass.sum")`, `bins2d["mass.sum"].image` and `as_image` transpose it once,
including on square grids. The [drawing adapter](../../calculate/bins/plot.py)
behind `BinNDResult.imshow` delegates to `image.display.draw()`.

[Alignment helpers](../../imaging/image/_arrays.py) apply the same rule to
masks, signals, noise fields and the second map of a composite. Raw arrays
already use image order. A rectangular shape can expose a mistaken transpose.
A square shape cannot. Pass a typed field before stripping its metadata.

## Processing and history

[ImageDataView](../../imaging/image/ops.py) forwards data, geometry, units and
labels. `ImageOps.derive` returns a new image and appends an `ImageOp(name, params)`
to `image.ops`. Supply new edges if an operation changes the shape.
`image.with_data(values)` replaces same-shaped values and keeps the previous
history. `repr(image)` summarises the steps. `ImageData.views()` lists
registered view classes. Use `ImageData.register_ops` to add a view to the
shared process registry, as in the [extension example](README.md).

| Operation | Effect |
| --- | --- |
| [Smooth and resample](../../imaging/image/smooth.py) | `image.process.smooth.gaussian(fwhm=2)` filters valid pixels. `kernel_scale()` returns `None` for uneven bins. Physical widths require uniform axes with units. |
| [Point-spread function](../../imaging/image/psf.py) | `gaussian_psf` builds a kernel and `convolve_psf` applies it. Wiener and Richardson–Lucy deconvolution can amplify noise. |
| [Noise](../../imaging/image/noise.py) | Gaussian noise takes either `sigma` or `snr`, with `sigma = abs(data) / snr`. Poisson variance is `(data + background) / exposure`. Supply `rng` for reproducibility. Both respect masks and leave non-finite pixels unchanged. |
| [Adaptive binning](../../imaging/image/adaptive.py) | PowerBin partitions cells by signal or squared signal-to-noise ratio. `AdaptiveMap.bin_num` records membership. `bin_value`, `bin_capacity` and `bin_count` describe regions. `value` and `data` expose the same painted array. Unassigned pixels remain non-finite. `to_image_data()` retains the source geometry. |
| [Morphology](../../imaging/image/morphology.py) | `image.process.morphology.gini` and `m20` accept a selection mask. Use `surface_brightness=True` to integrate over pixel area. |
| [Composition](compose.py) | `image.process.compose(other)` requests RGBA colours. `create_map_mask` makes complementary masks at `line_angle`. The transition width is a fraction of the diagonal. A nonpositive width gives a hard split. `blend_images`, `blend_stack` and `compose_maps` combine layers. |

## Display and colour

`compose_maps` crossfades the two independently coloured layers. A mask value
`w` gives the first layer weight `w` and the second weight `1 - w`. The same
weights interpolate alpha and premultiplied RGB. The result uses straight
RGBA and returns transparent black where both contributions vanish. Two
opaque layers stay opaque throughout the transition, so equal parts black
and white give grey `(0.5, 0.5, 0.5, 1)`. Non-finite samples contribute no
coverage by default. Use the original scalar maps for measurements.

The [display view](../../imaging/_display.py) registers alongside numerical
operations. `image.display.normalize()` produces a new scalar image with the
stretch recorded. `to_rgba` maps values to colours. [Drawing](display.py)
uses Matplotlib on demand. `display.draw` selects `imshow` for uniform grids
or `pcolormesh` for uneven grids. `display.contour(ax=ax, levels=..., filled=...)`
uses the bin centres and returns a contour set. `AdaptiveMap.display` delegates
to its painted image. RGBA composites drawn with `imshow_compose` use the first
image's uniform extent by default. Missing or uneven edges give pixel coordinates.
An explicit display extent overrides that choice.

- `add_colorbar(artist, loc="bottom")` and `image.display.add_colorbar` accept an artist or image. Drawing methods also accept `colorbar=True` or a side and `colorbar_kwargs`. A shared axes divider docks multiple bars. Adjust `size`, `pad`, `label_pad` and `tick_label_size`. [Panel groups](../panels/scales.py) share a fitted scale and one bar bound to the actual artist.
- `log=True` and `norm="log"` use positive samples or explicit limits. Automatically spaced contour levels become geometric. An existing artist determines the colour bar's scale. Conflicting scales raise an error. Zero-centred `symmetric=True` excludes log scaling. Other named scales include `linear`, `symlog`, `logit` and `asinh` when supported.
- `MapStyle` accepts a norm or a nonlinear stretch. `norm_for` matches invertible stretches to the colour bar. Histogram equalisation has no per-value inverse. Quantitative panels reject it.
- [Colour maps](cmaps.py) include `sauron` and `sauron_r`, also available as `vel_cmap` and `vel_cmap_r`. Credit Michele Cappellari and Eric Emsellem (Leiden, 2001) for the SAURON velocity palette used in SAURON and ATLAS³D. `SAURON_POSITIONS` and `SAURON_RGB` give the eleven control points with green at the midpoint. See [sources and project colours](../../../docs/plot_colors.md).

## Public types and imports

[Array aliases](../../imaging/image/_types.py) define `MapLike`, `MaskLike` and
`KernelWidth`. [Display annotations](_types.py) cover image, mesh, contour,
scatter and colour bar artists. Use `resolve_type_hints` for deferred types.
The calculator registers its own bin names. Both numerical imaging and
plotting stay independent of calculator imports at runtime. See the
[public type checks](../../../tests/test_plot_image_typehints.py) and
[method documentation contract](../../../tests/test_plot_image_docs.py).
