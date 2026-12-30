# Public API audit

[简体中文](audit.zh-CN.md) · [Navigation](README.md) · [Inventory](inventory.csv) · [Registered operations](registries.json)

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

654 modules · 1542 export paths · 912 export records · 586 candidates · 61 unlisted · 2023 members

| Scope | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `candidate` | 586 | 0 | 88 | 412 | 26 | 28 | 4 | 36 | 39 |
| `export` | 856 | 856 | 0 | 0 | 574 | 565 | 189 | 805 | 856 |
| `member` | 2023 | 0 | 0 | 1614 | 162 | 162 | 0 | 128 | 183 |
| `unlisted` | 61 | 0 | 5 | 46 | 2 | 2 | 0 | 0 | 0 |
| **Σ** | 3526 | 856 | 93 | 2072 | 764 | 757 | 193 | 969 | 1078 |

| Source area | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `_disclosure` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `analysis` | 284 | 129 | 0 | 103 | 100 | 100 | 52 | 141 | 137 |
| `calculate` | 1365 | 236 | 34 | 880 | 190 | 185 | 66 | 278 | 348 |
| `database` | 207 | 4 | 31 | 161 | 1 | 1 | 3 | 4 | 4 |
| `extensions` | 575 | 187 | 9 | 347 | 201 | 211 | 2 | 217 | 218 |
| `filters` | 43 | 11 | 0 | 32 | 11 | 11 | 0 | 11 | 11 |
| `gravity` | 21 | 10 | 0 | 0 | 12 | 8 | 0 | 11 | 14 |
| `imaging` | 296 | 76 | 1 | 143 | 77 | 75 | 23 | 90 | 121 |
| `kernels` | 204 | 34 | 11 | 139 | 31 | 31 | 2 | 37 | 39 |
| `log` | 11 | 3 | 3 | 5 | 3 | 3 | 0 | 3 | 3 |
| `orm` | 80 | 23 | 1 | 40 | 4 | 4 | 18 | 22 | 23 |
| `plot` | 90 | 32 | 0 | 44 | 31 | 32 | 7 | 33 | 37 |
| `products` | 19 | 16 | 0 | 3 | 15 | 12 | 1 | 16 | 16 |
| `snapshots` | 25 | 3 | 0 | 21 | 2 | 2 | 0 | 3 | 3 |
| `sql` | 49 | 9 | 3 | 36 | 5 | 5 | 2 | 9 | 9 |
| `sublink` | 11 | 0 | 0 | 3 | 7 | 5 | 1 | 8 | 8 |
| `transforms` | 11 | 4 | 0 | 6 | 4 | 4 | 0 | 4 | 4 |
| `util` | 61 | 13 | 0 | 29 | 14 | 16 | 3 | 13 | 14 |
| `viz` | 173 | 65 | 0 | 80 | 55 | 51 | 13 | 68 | 68 |
| **Σ** | 3526 | 856 | 93 | 2072 | 764 | 757 | 193 | 969 | 1078 |

| Role | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `calculator` | 3 | 3 | 0 | 0 | 3 | 3 | 0 | 3 | 3 |
| `class` | 169 | 78 | 26 | 45 | 46 | 33 | 18 | 72 | 84 |
| `configuration` | 8 | 6 | 0 | 0 | 5 | 2 | 2 | 6 | 6 |
| `enum` | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 7 |
| `exception` | 13 | 13 | 0 | 0 | 0 | 0 | 7 | 13 | 13 |
| `filter` | 15 | 14 | 0 | 1 | 14 | 14 | 0 | 14 | 14 |
| `function` | 820 | 345 | 55 | 359 | 342 | 345 | 0 | 341 | 367 |
| `interface` | 26 | 23 | 1 | 2 | 4 | 9 | 2 | 16 | 23 |
| `measurement` | 87 | 86 | 0 | 1 | 81 | 86 | 0 | 86 | 86 |
| `method` | 1652 | 0 | 0 | 1281 | 162 | 152 | 0 | 109 | 158 |
| `pipeline` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `post` | 35 | 27 | 0 | 0 | 33 | 35 | 0 | 35 | 35 |
| `postprocessor` | 55 | 55 | 0 | 0 | 55 | 55 | 1 | 55 | 55 |
| `property` | 371 | 0 | 0 | 333 | 0 | 10 | 0 | 19 | 25 |
| `record` | 213 | 148 | 11 | 50 | 12 | 6 | 124 | 143 | 150 |
| `result` | 45 | 44 | 0 | 0 | 0 | 0 | 39 | 43 | 45 |
| `transform` | 6 | 6 | 0 | 0 | 6 | 6 | 0 | 6 | 6 |
| **Σ** | 3526 | 856 | 93 | 2072 | 764 | 757 | 193 | 969 | 1078 |

### Distinct definitions with a shared export name

- `pynbodyext.extensions.image_posts.morphology.ImageClumps` · `pynbodyext.extensions.postprocessors.clumps.ImageClumps`
- `pynbodyext.extensions.image_posts.morphology.Isophote` · `pynbodyext.imaging.image.isophote_profile.Isophote`
- `pynbodyext.plot.panels.layers.Panel` · `pynbodyext.viz.layers.Panel`
- `pynbodyext.plot.panels.layout.PanelGrid` · `pynbodyext.viz._panels.PanelGrid`
- `pynbodyext.database.study.StudyPersistenceError` · `pynbodyext.orm.study.StudyPersistenceError`
- `pynbodyext.plot.panels.partition.partition` · `pynbodyext.viz._panels.partition`
- `pynbodyext.imaging.photometry._render.render` · `pynbodyext.imaging.volume.render.render`

### Functions sharing a path with a submodule

- `pynbodyext.imaging.volume.render` → `pynbodyext.imaging.volume.render.render`
- `pynbodyext.plot.panels.partition` → `pynbodyext.plot.panels.partition.partition`

<!-- /api-audit -->

## Historical baseline at TASK-0016

The first audit counted 414 exported classes and 260 functions. Of those 674 definitions,
39 lacked an authored docstring (24 calculation, 13 ORM, 2 SQL), 242 had one line and
65 had a standard Examples section. The [stellar bar pilot](bars.md) raised Examples
coverage from 10 to 15 of the 225 names in `properties.__all__`. TASK-0017 then added
the missing docstrings and examples across the package. The [current catalogue](disclosure.md)
uses the flat list defined in [ADR-069](../adr/0069-flat-disclosure.md).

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
