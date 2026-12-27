# Maintaining analysis functions

[中文](AGENTS.zh-CN.md) · [Package guide](../AGENTS.md) · [Analysis map](README.md)

- Place functions and their result records together. Importing analysis must leave concrete calculator modules unloaded. Resolve a necessary upstream calculator only on the execution path that needs it, as in [orbit measurements](catalogues/environment.py).
- Use [catalogue columns](../kernels/catalogue.py) for physical cuts and [grouping](../kernels/catalogue_groups.py) for stable bins. A mask can hide its column's units. Convert edges in the primary column's frame with `values_in_column`. Test with `python -m pytest tests/test_catalogue_columns.py`.
- Project a mapping or study once with [timeline_values](histories/timeline.py). Use `snapshot_axis` for increasing cosmic ages. Missing epochs keep their reasons. A cadence break marks the later endpoint without removing a measurement.
- Before indexing detached [tracks](histories/trajectories.py), call `validate_tracks`. Keep repeated queries in row order. Require unique IDs for a physical cohort. An omitted velocity is unavailable. Test one consumer first, then run `python -m pytest tests/test_particle_history_integration.py tests/test_particle_trajectories.py`.
- Check [import boundaries](../../tests/test_property_domains.py) and follow the [measurement guide](../properties/AGENTS.md) when changing curated names.
