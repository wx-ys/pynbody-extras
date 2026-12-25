# Public API audit

[简体中文](audit.zh-CN.md) · [Navigation](README.md) · [Inventory](inventory.csv) · [Registered operations](registries.json)

## Main findings at TASK-0016

The 674 distinct exported Python classes and routines comprise 414 classes and 260 functions.
Among these, 39 lacked an authored docstring (24 calculation, 13 ORM, 2 SQL), 242 had
one line and 65 had a standard Examples section. Phase the work by role. A missing
example for a user operation matters more than a missing formula on a configuration type.

`properties.__all__` exposes 225 names. The pilot raised standard Examples coverage
from 10 to 15 in that namespace. Its five other documented entries belong to
`calculate`, profile methods and `extensions.properties.generic`. The [pilot guide](bars.md)
compares estimators and demonstrates why a shared task label is insufficient for selection.

## How to read the current inventory

The [installed catalogue](disclosure.md) combines public APIs and registered host operations in a
flat list filtered by kind and system. [Worked examples](workflows.md) demonstrate how to combine
tools. Assess the scientific suitability of a calculation independently of its example coverage.

Distinguish definitions, export paths and tool IDs. One object may have several import aliases.
Two packages define different `ImageClumps` objects. Check the full path and role.
When a module and a function share a path, use `exports` for public calls and `import_module`
to inspect the module.

The [CSV](inventory.csv) contains one row per source module, exported object, additional
candidate or member. The tables below exclude modules, values and type aliases.
They describe the current source. An area is the defining package, so
a re-export can contribute to a different area's count.

- **export** covers `__all__` in every non-private module, including conditional native
  and lazy names, plus root `__version__`, `logger`, `disclose`, `Database` and `StudyTable`.
  It also includes eligible public calculators, filters and transforms defined in trusted
  extension modules. Their definition paths suffice without extra top-level aliases.
  Group package classes and routines by defining module and qualified name. List
  value and type-alias bindings per path. These can refer to the same value.
- **candidate** covers directly defined public-spelling functions and classes in
  non-private modules without `__all__`, such as `sublink.SubLinkTree`. **unlisted**
  covers remaining such definitions in modules with explicit exports. Neither makes
  a promise of API support. Check the package guide before recommending a route.
- **member** counts Python methods and properties once per declaring owner, including
  private mixins used by public classes. Include `__call__`, `__getitem__`, `__iter__`,
  `__enter__` and `__exit__` for user operations. An assigned alias keeps its own row
  and points at `implemented_by`. Resolve a shared implementation before counting
  separate fixes for missing member documentation.
- `parameters` gives inspected names in order, omitting receivers. A question mark
  means signature introspection failed. `attributes` lists local public annotations
  including configuration fields. Neither column is a complete runtime schema.
  `sections` contains underlined headings. `documentation` and `summary` come from
  source docstrings, excluding inherited text and automatic dataclass signatures.
- `role` uses calculator ancestry, protocols and a few naming conventions for results
  and configuration. A generic record can be either input or output. The audit excludes
  unexported private helpers, external base classes, unannotated instance data,
  dynamically synthesized attributes without Python definitions and raw C++ symbols.

<!-- api-audit -->

476 modules · 1252 export paths · 739 export records · 363 candidates · 40 unlisted · 1764 members

| Scope | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `candidate` | 363 | 0 | 88 | 210 | 23 | 26 | 3 | 32 | 33 |
| `export` | 683 | 683 | 0 | 0 | 448 | 446 | 156 | 635 | 683 |
| `member` | 1764 | 0 | 0 | 1417 | 130 | 130 | 0 | 115 | 172 |
| `unlisted` | 40 | 0 | 5 | 27 | 2 | 2 | 0 | 0 | 0 |
| **Σ** | 2850 | 683 | 93 | 1654 | 603 | 604 | 159 | 782 | 888 |

| Source area | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `_disclosure` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `analysis` | 66 | 61 | 0 | 0 | 37 | 37 | 26 | 66 | 66 |
| `calculate` | 1342 | 235 | 36 | 863 | 184 | 180 | 66 | 273 | 342 |
| `database` | 208 | 4 | 31 | 162 | 1 | 1 | 3 | 4 | 4 |
| `extensions` | 442 | 140 | 9 | 264 | 151 | 162 | 1 | 167 | 167 |
| `filters` | 39 | 10 | 0 | 29 | 10 | 10 | 0 | 10 | 10 |
| `gravity` | 11 | 4 | 0 | 0 | 8 | 6 | 0 | 8 | 8 |
| `imaging` | 204 | 52 | 1 | 82 | 64 | 66 | 17 | 64 | 95 |
| `kernels` | 57 | 27 | 9 | 16 | 26 | 26 | 1 | 30 | 30 |
| `log` | 11 | 3 | 3 | 5 | 3 | 3 | 0 | 3 | 3 |
| `orm` | 80 | 23 | 1 | 40 | 4 | 4 | 18 | 22 | 23 |
| `plot` | 89 | 32 | 0 | 44 | 30 | 31 | 7 | 32 | 36 |
| `products` | 13 | 13 | 0 | 0 | 12 | 9 | 1 | 13 | 13 |
| `sql` | 49 | 9 | 3 | 36 | 5 | 5 | 2 | 9 | 9 |
| `sublink` | 11 | 0 | 0 | 3 | 7 | 5 | 1 | 8 | 8 |
| `transforms` | 11 | 4 | 0 | 6 | 4 | 4 | 0 | 4 | 4 |
| `util` | 53 | 9 | 0 | 25 | 10 | 12 | 3 | 9 | 10 |
| `viz` | 163 | 56 | 0 | 79 | 46 | 42 | 13 | 59 | 59 |
| **Σ** | 2850 | 683 | 93 | 1654 | 603 | 604 | 159 | 782 | 888 |

| Role | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `calculator` | 3 | 3 | 0 | 0 | 3 | 3 | 0 | 3 | 3 |
| `class` | 157 | 73 | 26 | 39 | 43 | 32 | 18 | 69 | 79 |
| `configuration` | 8 | 6 | 0 | 0 | 5 | 2 | 2 | 6 | 6 |
| `enum` | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 7 |
| `exception` | 12 | 12 | 0 | 0 | 0 | 0 | 7 | 12 | 12 |
| `filter` | 14 | 13 | 0 | 1 | 13 | 13 | 0 | 13 | 13 |
| `function` | 515 | 266 | 55 | 151 | 263 | 267 | 0 | 262 | 286 |
| `interface` | 26 | 23 | 1 | 2 | 4 | 9 | 2 | 16 | 23 |
| `measurement` | 75 | 74 | 0 | 1 | 69 | 74 | 0 | 74 | 74 |
| `method` | 1435 | 0 | 0 | 1126 | 130 | 120 | 0 | 96 | 147 |
| `pipeline` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `post` | 28 | 22 | 0 | 0 | 26 | 28 | 0 | 28 | 28 |
| `postprocessor` | 33 | 33 | 0 | 0 | 33 | 33 | 1 | 33 | 33 |
| `property` | 329 | 0 | 0 | 291 | 0 | 10 | 0 | 19 | 25 |
| `record` | 184 | 127 | 11 | 43 | 7 | 6 | 114 | 121 | 128 |
| `result` | 17 | 17 | 0 | 0 | 0 | 0 | 15 | 16 | 17 |
| `transform` | 6 | 6 | 0 | 0 | 6 | 6 | 0 | 6 | 6 |
| **Σ** | 2850 | 683 | 93 | 1654 | 603 | 604 | 159 | 782 | 888 |

### Distinct definitions with a shared export name

- `pynbodyext.extensions.image_posts.morphology.ImageClumps` · `pynbodyext.extensions.postprocessors.clumps.ImageClumps`
- `pynbodyext.plot.panels.layers.Panel` · `pynbodyext.viz.layers.Panel`
- `pynbodyext.plot.panels.layout.PanelGrid` · `pynbodyext.viz._panels.PanelGrid`
- `pynbodyext.database.study.StudyPersistenceError` · `pynbodyext.orm.study.StudyPersistenceError`
- `pynbodyext.plot.panels.partition.partition` · `pynbodyext.viz._panels.partition`

### Functions sharing a path with a submodule

- `pynbodyext.imaging.volume.render` → `pynbodyext.imaging.volume.render.render`
- `pynbodyext.plot.panels.partition` → `pynbodyext.plot.panels.partition.partition`

<!-- /api-audit -->

## Check registered operations

Read `counts` in the [registration inventory](registries.json) for this build. The `listed` and
`hidden` counts separate suggested columns from those intended for use through factories.
`query_factories` describes query constructors, `statistics` gives example tokens for matchers,
and `transforms` describes bin field transforms. The inventory also includes axes, grammar,
Post operations and image views. It cannot enumerate every parameter combination or track
registrations added to another process after installation.

1. Compare the estimators in the [stellar bar examples](bars.md). Check required fields,
   conditional dependencies, reference frame, empty or masked inputs and units.
2. Distinguish receivers such as `image.smooth` and `volume.smooth`. After checking geometry,
   verify live data availability and archive replay conditions independently.
3. Review each method's input requirements, failure states and side effects. Distinguish
   database reads and writes and check snapshot and recovery semantics.

## Reproduce

Run from the repository root in the full Python 3.11 development environment with the compiled
native extension and SQLAlchemy. The first command reports JSON diagnostics from live source.
The second checks generated files. The last checks source ownership and examples. To regenerate,
run `uv run --no-sync python scripts/refresh_disclosure.py` and review the CSV, registry
inventory and both generated report regions together.

```sh
uv run --no-sync python scripts/build_disclosure.py --audit-docs
uv run --no-sync python scripts/refresh_disclosure.py --check
uv run --no-sync python -m pytest -q tests/test_api_audit.py tests/test_registry_audit.py tests/test_bin_operation_sources.py
```
