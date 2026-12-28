# Maintaining product I/O

[中文](AGENTS.zh-CN.md) · [Package guide](../AGENTS.md) · [Product map](README.md)

- Keep live simulation I/O in [snapshots](../snapshots/AGENTS.md). Consume its checked metadata and native row sources for bounded selections. Keep product schemas and explicit arbitrary HDF5 mappings here.
- Keep file readers and writers independent of concrete particle measurements and postprocessors. Import file-format dependencies on the relevant execution path. Share [grid layout checks](_layout.py) and [particle chunk validation](_chunks.py).
- Preserve axis order, cell edges, physical units and conversion contexts. Respect the format's creation safeguards. For streamed HDF5 grids, publish completion only after validating every block. Readers must reject incomplete products.
- Exercise [grid I/O](../../tests/test_products.py), [field collections](../../tests/test_field_products.py), [chunked inputs](../../tests/test_particle_chunks.py) and [partial writes](../../tests/test_viz_grid_io.py). Check [isolated imports](../../tests/test_independent_calculators.py) and follow the [measurement guide](../properties/AGENTS.md) for public names.
