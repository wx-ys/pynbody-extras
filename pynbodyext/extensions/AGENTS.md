# Maintaining scientific providers

[简体中文](AGENTS.zh-CN.md) · [Authoring](README.md) · [Parent guide](../AGENTS.md) · [ADR-067](../../docs/adr/0067-framework-boundaries.md)

1. Import the contracts of the receiving host. Avoid importing other provider families or the calculator facade. The [layer check](../../tests/test_package_layers_contract.py) covers function-local imports too.
2. Put independent numerical routines in [kernels](../kernels/AGENTS.md), shared parameter and source checks in [_shared](_shared/), and computations that require live membership in [bin measurements](../calculate/bins/_measurements/). Use [adapters](../calculate/bins/_adapters/) for column identities and value conversions.
3. Keep package initializers empty of registrations. The [loader](../_assembly.py) imports direct public modules in sorted order in the six host directories only. Import independent calculators explicitly. A bin module can declare a local zero-argument `register()` for grouped columns. Do not also call it at import. A name must be unique within a family. Never reassign a stored identity to a different measurement.
4. Exercise [fresh imports and failures](../../tests/test_extension_discovery.py), [queries](../../tests/test_bin_providers.py), [operations](../../tests/test_host_posts.py), [calculators](../../tests/test_property_providers.py) and [numerical kernels](../../tests/test_numerical_kernels.py). Compare units, axes, masks, invalid values, current public imports, detached data and recipe identity.
5. Write an English [NumPy-style docstring](../../docs/agent/docstrings.md) on each registered implementation. Start with one sentence. Match `Parameters` to the public settings, then provide `Returns`, `Notes` and executable `Examples`. Omit `Parameters` for operations without settings. For a generated family of columns, share the sample and selection with [ColumnGroup](../calculate/bins/_column_docs.py) and describe each output beside its declaration.
6. Run `python scripts/build_disclosure.py --audit-docs` to locate missing sections or invalid parameters. Run `python scripts/refresh_disclosure.py` in the project environment, review the generated changes and repeat with `--check`. Test the [registry inventory](../../tests/test_registry_audit.py) and [flat catalogue](../../tests/test_flat_discovery.py).

Use `Post.qualified()` for a complete inventory. Short names collide across families. A profile can use
`conditional_requires={"pattern_speed": ("pattern_speed2",)}` to add a column when a Boolean setting
that defaults to False is enabled. This declaration drives execution and the published requirements.

The [release catalogue](../../docs/adr/0069-flat-disclosure.md) discovers public calculator classes defined
in direct provider modules by their role. Keep intermediate classes private or declare `__discover__ = False`
on that class. A catalogue entry needs no new facade export. Curated public imports and recipe replay
use trusted names in the [generated routes](../_routes.py). The installed reader serves a snapshot.
Registering a new operation in the current process changes live host lookups only.

## Local checks by role

- `measurement` providers use [explicit imports and discovery](../../tests/test_property_providers.py).
- `postprocessor` providers share the [source and replay contract](../../tests/test_postprocessors.py) and [discovery checks](../../tests/test_property_providers.py).
- `post` declarations need a stable operation ID and [host checks](../../tests/test_host_posts.py).
