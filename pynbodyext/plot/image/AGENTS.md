# Maintaining image display

[简体中文](AGENTS.zh-CN.md) · [Plotting](../AGENTS.md) · [Numerical imaging](../../imaging/AGENTS.md) · [Examples](README.md) · [Image contracts](REFERENCE.md)

- Keep Matplotlib artists in [display.py](display.py), colour lookup in [cmaps.py](cmaps.py) and RGBA composition in [compose.py](compose.py). Use the [display view](../../imaging/_display.py) for typed user methods. Keep its single deferred adapter import and avoid runtime imports of calculators or `viz`.
- Re-export the existing [image types](../../imaging/image/__init__.py). [ImageOps.derive](../../imaging/image/ops.py) preserves metadata and records operations. Restore the shared registry after [registration tests](../../../tests/test_plot_image_ops.py).
- [Array helpers](../../imaging/image/_arrays.py) align fields and masks by type. Transpose typed bin grids even when square. Keep plain arrays in row order. Check [bin orientation](../../../tests/test_plot_image_bins.py) and [pixel extents](../../../tests/test_plot_image_pixels.py) after changing image placement.
- Resolve deferred image and artist annotations through [_types.py](_types.py). Check [import boundaries](../../../tests/test_image_boundary_contract.py), [public types](../../../tests/test_plot_image_typehints.py) and [public exports](../../../tests/test_plot_image_public_api.py).
- Document each public view method's parameters, return value, example and backing function per the [docstring contract](../../../tests/test_plot_image_docs.py). Check [image and colour bar normalization](../../../tests/test_plot_image_logscale.py) and [composites](../../../tests/test_plot_image_compose.py) after changing scales.
