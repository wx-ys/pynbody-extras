# Visualization contributors

[简体中文](AGENTS.zh-CN.md) · [Usage](README.md) · [Parent](../AGENTS.md)

Read [ADR-045](../../docs/adr/0045-visualization-and-field-storage.md).
Keep adapters in this package and calculations in their owning packages.
Preserve eager versus bound execution and explicit physical geometry.
Follow [ADR-056](../../docs/adr/0056-simulation-imaging-and-figures.md).
Keep SQL, `plot` and Matplotlib unloaded during import and scalar measurements.
Delegate measured images to [panel layout](../plot/panels/layout.py). Keep
registration against the observation and tile offsets here. Never write files while encoding
a signature. Test both native and fallback paths with [scenes](../../tests/test_viz_scenes.py),
[observations](../../tests/test_viz_observations.py) and [storage](../../tests/test_viz_storage.py).

Keep [interactive sessions](interactive/__init__.py), canvas events, navigation and
recording together. Load them on first use through the [viz exports](__init__.py).
Check [interaction and replay](../../tests/test_viz_interactions.py).

The [grid adapter](grid_io.py) owns sampling, scratch storage and atomic publication.
The [field writer](../properties/_field_blocks.py) owns HDF5 layout, units and block
coverage. Verify [streaming and failures](../../tests/test_viz_grid_io.py).
