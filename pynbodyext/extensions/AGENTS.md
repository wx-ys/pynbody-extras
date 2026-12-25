# Maintaining scientific providers

[简体中文](AGENTS.zh-CN.md) · [Authoring](README.md) · [Parent guide](../AGENTS.md) · [ADR-065](../../docs/adr/0065-host-extensions.md)

1. Keep imports directed from a provider to its host modules. Use [adapters](../calculate/bins/_adapters/) for value conversions. Share numerical routines in [measurement helpers](../calculate/bins/_measurements/), [imaging](../imaging/) or [utilities](../util/). Do not import another provider family or the calculator facade. The [layer check](../../tests/test_package_layers_contract.py) covers local imports too.
2. Keep package initializers empty of registrations. The [loader](../_assembly.py) imports direct public modules in sorted order. A bin module can declare a local zero-argument `register()` for grouped columns. Do not also call it at import. A name must be unique within a family. Never reassign a stored identity to a different measurement.
3. Exercise [fresh imports and failures](../../tests/test_extension_discovery.py), [queries](../../tests/test_bin_providers.py), [operations](../../tests/test_host_posts.py) and [calculators](../../tests/test_property_providers.py). Compare units, axes, masks, invalid values, old import routes, detached data and recipe identity.
4. Write a scientific docstring with notes and a runnable example. Follow the [disclosure protocol](../../docs/agent/docstrings.md). Run `python scripts/refresh_disclosure.py` from the project environment before publishing. Check the generated changes and run the same command with `--check`. Runtime discovery is independent of these generated files.

Use `Post.qualified()` for a complete inventory. Short names collide across families. When documenting a registration in its own file, include a `Discovery` section containing e.g. `{"registration": "registry/derived/demo_populated"}`. Without a reviewed example, the offline guide can show how to inspect a declaration but cannot infer its science.
