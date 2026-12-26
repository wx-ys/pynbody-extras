# ADR-061 · Scientific source layout

[简体中文](0061-scientific-source-layout.zh-CN.md) · [TASK-0019](../work/TASK-0019/en.md) · [PR #136](https://github.com/wx-ys/pynbody-extras/pull/136)

> **Compatibility update.** [ADR-067](0067-framework-boundaries.md) and [ADR-068](0068-scientific-inputs.md) supersede the requirements below to keep legacy module aliases and readers. Use the [package map](../../pynbodyext/README.md) for current imports and extensions.

## Decision

Keep the package and calculator orders in [CONTEXT](../../CONTEXT.md). Use subpackages within an existing layer when modules share a computational responsibility. File counts help locate crowded directories but do not set architectural limits. Keep imports explicit and subpackage initializers light.

- Import unit conversion and increasing-edge checks from util.arrays. Physical Cartesian edges and pixel areas belong to bin geometry. Gas emission and column densities consume that geometry.
- Keep one executor, one science registration path and the existing built-in module names. Collect SPH implementation details separately from the scientific bin kernels. Keep the public render and preparation interfaces.
- Start with catalogue operations and separate history calculations. Shared neighbourhood geometry belongs below both. Preserve existing imports and keep classes with class-path storage keys in place. Preserve topic identifiers independently of Markdown source paths.
- Group the interactive implementation under its current import name. Keep file publication and stream selection in viz. The product writer owns the on-disk field layout and checks for complete block coverage.

## Compatibility and review

The [properties initializer](../../pynbodyext/properties/__init__.py) lists the relocated
modules explicitly. [Import aliases](../../pynbodyext/util/_module_aliases.py) point both
paths to one module object. Keep the old `__module__` of its public functions and classes
for pickle and evaluated signatures. A reload may replace a registered type only when
its qualified name and declaring module agree, including two paths to the same loaded
module. The source index follows the implementation path. Discovery keeps the previous
lookup paths. Static checkers read explicit forwarding stubs at the old locations.
This retains a file per historical import at the package root. Only the domain files
contain implementations. Do not create a flat alias for a new measurement module.

Tools that locate source files should use the domain path. Before the properties
initializer runs, `find_spec` can miss a historical alias. Explicitly reloading a
domain module can expose the new module name on recreated classes. Ordinary imports
and historical pickle lookups resolve through the aliases.

Keep signatures and the explicit names in [ADR-032](0032-flat-packages-and-sql-backends.md). Re-exporting a Measurement under another name cannot restore a historical record key. Keep the [ADR-056](0056-simulation-imaging-and-figures.md) lazy display edge. Do not add new dependencies, change native code or alter an estimator. Compare the same inputs and exercise legacy imports, both annotation and scientific registries, cold import graphs and result reconstruction before review.
