# Maintaining numerical imaging

[简体中文](AGENTS.zh-CN.md) · [Parent](../AGENTS.md) · [Usage](README.md) · [Plotting](../plot/AGENTS.md)

Read [ADR-056](../../docs/adr/0056-simulation-imaging-and-figures.md).
Keep measurement values and numerical algorithms here. The [bin layer](../calculate/bins/AGENTS.md)
owns queries, Posts and Plans. [viz](../viz/AGENTS.md) adapts scenes and observations.

- [ImageData](image/data.py) owns the conversion from typed `(x, y)` bins to `[y, x]` arrays. Use [alignment helpers](image/_arrays.py) for masks and secondary fields. Preserve conversion context and explicit edges. See [orientation tests](../../tests/test_plot_image_bins.py) and [image contracts](../plot/image/REFERENCE.md).
- [Search calibration](photometry/_calibration.py) and [bootstrap](photometry/_bootstrap.py) reuse [experiments](photometry/experiments.py). Read [ADR-091](../../docs/adr/0091-photometric-calibration.md) before changing noise, failures or thresholds. Run both [validation suites](../../benchmarks/photometric_validation.md).
- [Photometric fits](photometry/_fit.py) and [renders](photometry/_render.py) share [laws](photometry/_profiles.py) and [detector integration](photometry/_grid.py). Read [results](photometry/result.py) without running a solver. Consult [ADR-084](../../docs/adr/0084-photometric-decomposition.md) and [focused tests](../../tests/README.md) before changing definitions.
- Keep one [operation registry](image/ops.py). Finish type registration before the [readiness notification](image/__init__.py). Check both import orders and `image.post` in [ownership tests](../../tests/test_plot_image_ownership.py).
- [Camera](../util/camera.py) defines the detector. [Shared traversal](volume/_observation.py), [reducers](volume/_reduce.py) and [transfer](volume/transfer.py) separate field support, linear bands, coverage and transmittance. Check [ray reuse](../../tests/test_viz_shared_rays.py) and [volume imports and replay](../../tests/test_imaging_volume_boundary.py).
- [Registration](registration.py) converts each map in its own cosmological context. Equal shapes alone do not establish a shared frame.
- Keep `calculate` and `viz` out of runtime imports. The only permitted runtime import of `plot` is the deferred call from [the display view](_display.py) to [plot adapters](../plot/_adapters.py). Leave Matplotlib unloaded for numerical operations and RGB triple replay. Verify [package layers](../../tests/test_package_layers_contract.py) and [fresh imports](../../tests/test_imaging_boundaries.py).
