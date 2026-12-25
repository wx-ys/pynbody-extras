# Maintaining analysis functions

[中文](AGENTS.zh-CN.md) · [Package guide](../AGENTS.md) · [Analysis map](README.md)

- Place functions and their result records together. Importing analysis must leave concrete calculator modules unloaded. Resolve a necessary upstream calculator only on the execution path that needs it, as in [orbit measurements](catalogues/environment.py).
- Share numerical work through [kernels](../kernels/). Validate [catalogue columns](../kernels/catalogue.py) separately from [axis assignment and stable grouping](../calculate/bins/_adapters/catalogue.py). Preserve units, identifiers, missing epochs and input order.
- Check [catalogue columns](../../tests/test_catalogue_columns.py), [particle trajectories](../../tests/test_particle_trajectories.py) and [import boundaries](../../tests/test_property_domains.py). Follow the [measurement guide](../properties/AGENTS.md) when changing curated names.
