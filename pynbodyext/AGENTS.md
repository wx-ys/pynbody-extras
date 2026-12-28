# Choose the owner of a change

[Simplified Chinese](AGENTS.zh-CN.md) · [Repository workflow](../AGENTS.md) · [Package map](README.md) · [Adding scientific providers](extensions/AGENTS.md)

First [locate a symbol, module or question](../docs/agent/locate.md). Read the matching local guide, contract section and tests.

| Change | Owner |
| --- | --- |
| Snapshot I/O, family access and derived arrays | [Snapshots](snapshots/AGENTS.md) · [Particle input checks](util/_particle_fields.py) |
| New calculator, result postprocessor or registered operation | [Choose by role](../docs/agent/implementation.md) · [Host contracts](extensions/AGENTS.md) |
| Trajectories, timeline, array computation or independent files | [Analysis](analysis/AGENTS.md) · [Kernels](kernels/AGENTS.md) · [Products](products/AGENTS.md) |
| Graph nodes, execution, bin queries or in-memory stores | [Calculate](calculate/AGENTS.md) |
| Particle selection, frame changes or a scientific measurement | [Filters](filters/AGENTS.md), [transforms](transforms/AGENTS.md), [properties](properties/AGENTS.md) |
| Gravity, numerical imaging or figures | [Gravity](gravity/AGENTS.md), [imaging](imaging/AGENTS.md), [plotting](plot/AGENTS.md) |
| Scene adapters and external visual products | [Visualization](viz/AGENTS.md) |
| Save and recovery workflows, metadata or a database dialect | [Database](database/AGENTS.md), [ORM](orm/AGENTS.md), [SQL](sql/AGENTS.md) |
| Shared types, arrays or dependency detection | [Utilities](util/AGENTS.md) |

## Package-level files

- [`__init__.py`](__init__.py) owns the version and exposes the [logger](log.py). `Database`, `StudyTable` and [`disclose`](_disclosure.py) load on first access. Keep the [mypy plugin](_mypy_plugin.py) out of application imports.
- [`_sublink_io.py`](_sublink_io.py) validates HDF5 columns. [sublink.py](sublink.py) follows tree pointers independently of calculators. Check [input](../tests/test_sublink_io.py), [topology](../tests/test_sublink.py) and [fresh imports](../tests/test_flat_packages.py).

## Public documentation

Follow the [scientific docstring contract](../docs/agent/docstrings.md) when adding or migrating an entry.
Write the summary and sections beside the implementation. The [catalogue builder](../scripts/build_disclosure.py)
reads the final signatures and the host registries. Run `python scripts/build_disclosure.py --audit-docs`
for live source diagnostics, then [regenerate and check the release files](../docs/agent/audit.md).
Use `disclose()` for a flat map of tool identifiers to English summaries. Filter by kind and system
independently, for example `disclose(kind="post", system="profile")`.
See [the reader guide](../docs/agent/README.md) and [ADR-069](../docs/adr/0069-flat-disclosure.md).

## Naming and dependencies

Choose a module name that describes the operation or quantity. Use `snake_case` for files and functions,
`PascalCase` for classes and a leading underscore for private helpers. Start a module with an English
docstring explaining its responsibility. Group new public names with related exports in `__init__.py`.
Before moving a class, check its import path, `signature_name` and round trips through stored recipes.

Check the [layer contract](../tests/test_package_layers_contract.py) before adding an import.
Compare `python tests/import_graph.py --eager --cycles` with `python tests/import_graph.py --cycles`
to distinguish startup and deferred imports. Run `python -m pytest tests/test_package_guides.py`
after editing navigation.

## Source ownership

[Pure numerical kernels](kernels/AGENTS.md) operate on values. [Products](products/AGENTS.md)
own data formats and I/O. [Analysis](analysis/AGENTS.md) combines catalogues, histories
and measured data. [Host declarations](_wiring.py) list trusted protocols.
[Discovery](_assembly.py) loads host extensions on demand. Independent calculators
use explicit imports. A release can index a calculator by definition path without adding a
package-level export or changing its recipe identity. See [ADR-067](../docs/adr/0067-framework-boundaries.md).
