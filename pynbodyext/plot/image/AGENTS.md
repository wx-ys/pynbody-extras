# Maintaining image operations

[Simplified Chinese](AGENTS.zh-CN.md) · [Plotting guidelines](../AGENTS.md) · [Extension example](README.md) · [Image contracts](REFERENCE.md)

- [data.py](data.py) stores geometry, labels and operation history. [ops.py](ops.py) defines views and the registry. Use `ImageOps.derive` to preserve metadata. Restore the process registry after [registration tests](../../../tests/test_plot_image_ops.py).
- [Array adapters](_arrays.py) use `aligned_values` and `aligned_mask` to align by type. Transpose binned grids even when square. Preserve raw array orientation. Cover square, rectangular and uneven grids in [bin tests](../../../tests/test_plot_image_bins.py).
- Keep calculator imports out of runtime code. Resolve deferred annotations through [_types.py](_types.py). Check [import boundaries](../../../tests/test_image_boundary_contract.py) and [public types](../../../tests/test_plot_image_typehints.py).
- Document each public method's parameters, return value, example and backing function per the [docstring contract](../../../tests/test_plot_image_docs.py). Check [image and colour bar normalization](../../../tests/test_plot_image_logscale.py) after changing scales.
