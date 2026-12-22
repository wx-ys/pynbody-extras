# Visualization contributors

[简体中文](AGENTS.zh-CN.md) · [Usage](README.md) · [Parent](../AGENTS.md)

Read [ADR-045](../../docs/adr/0045-visualization-and-field-storage.md).
Keep adapters in this package and calculations in their owning packages.
Preserve eager versus bound execution and explicit physical geometry.
Keep SQL and pyplot optional at import. Never write files while encoding
a signature. Test both native and fallback paths with [scenes](../../tests/test_viz_scenes.py),
[observations](../../tests/test_viz_observations.py) and [storage](../../tests/test_viz_storage.py).
