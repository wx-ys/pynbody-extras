# Find a calculation or its implementation

[简体中文](README.zh-CN.md) · [Installation](../README.md#installation) · [Examples](../examples/README.md) · [Architecture](../docs/design/architecture.md) · [Contributor guide](AGENTS.md) · [Adding scientific providers](extensions/README.md)

## Start with a snapshot

| Goal | Python entry point | Where to look |
| --- | --- | --- |
| Load a snapshot or derive a gas field | `pynbody.load`, `pynbodyext.snapshots` | [Native readers and gas fields](snapshots/README.md) |
| Select particles and set the reference frame | `.filter(...)` and `.transform(...)` | [Filters](filters/README.md) and [transforms](transforms/README.md) |
| Measure a galaxy, compare catalogues or analyse gas | `pynbodyext.properties` | [Measurements by topic](properties/README.md) |
| Build a radial profile or a map | `Bin1D`, `BinND` | [Bins and queries](calculate/bins/README.md) and [migration by measurement](calculate/bins/MIGRATION.md) |
| Define a new quantity or combine outputs | `PropertyBase`, `PostprocessorBase`, `Pipeline` | [Calculation graph](calculate/README.md) and [execution](calculate/runtime/README.md) |
| Evaluate isolated or periodic gravity, including tides | `pynbodyext.gravity` | [Gravity](gravity/README.md) and [native implementation](../cpp/README.md) |
| Follow progenitors and draw a tree | `SubLinkTree` and `plot_merger_tree` | [Tree topology](sublink.py), [HDF5 input](_sublink_io.py) and [plots](plot/README.md) |
| Measure or process maps and volumes | `ImageData`, `RenderResult` | [Numerical imaging](imaging/README.md) |
| Draw images, group colour bars and zoom | `plot.panels.draw`, `viz.panels` | [Drawing](plot/README.md), [image operations](plot/image/README.md) |
| Observe simulations, arrays and saved volumes | `viz.scene`, `viz.view`, `viz.HDF5Storage` | [Visualization](viz/README.md) |
| Find a field, match IDs or check native support | `get_array`, `match_ids` and `native_import_error` | [Utility modules](util/README.md) |

## Follow one result

`calculator.run(sim)` evaluates a graph and returns a [Result](calculate/result/result.py).
The [store contract](calculate/store/README.md) describes how to identify a recipe,
encode its value and retrieve an exact version.

When you call `result.save(db)`, [Database](database/README.md) coordinates the input
and the save. The [ORM](orm/README.md) links the input, recipe and run to a receipt.
The [SQL adapter](sql/README.md) writes the payload and updates the current version.
An exported [StudyTable](calculate/study/table.py) can be read after closing the database.

Calculations and detached tables work without SQLAlchemy. The full installation
adds database support. See the [import migration](../docs/adr/0032-flat-packages-and-sql-backends.md)
for earlier module names and stored recipe identifiers.

## Source ownership

[Pure numerical kernels](kernels/README.md) operate on values. [Products](products/README.md)
own data formats and I/O. [Analysis](analysis/README.md) combines catalogues, histories
and measured data. [Host declarations](_wiring.py) list trusted protocols.
[Discovery](_assembly.py) loads host extensions on demand. Independent calculators
use explicit imports. See [ADR-067](../docs/adr/0067-framework-boundaries.md).
