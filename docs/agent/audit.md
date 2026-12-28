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

545 modules · 1387 export paths · 808 export records · 423 candidates · 47 unlisted · 1892 members

| Scope | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `candidate` | 423 | 0 | 89 | 264 | 25 | 28 | 4 | 35 | 36 |
| `export` | 752 | 752 | 0 | 0 | 502 | 499 | 170 | 704 | 752 |
| `member` | 1892 | 0 | 0 | 1522 | 146 | 146 | 0 | 122 | 180 |
| `unlisted` | 47 | 0 | 5 | 32 | 2 | 2 | 0 | 0 | 0 |
| **Σ** | 3114 | 752 | 94 | 1818 | 675 | 675 | 174 | 861 | 968 |

| Source area | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `_disclosure` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `analysis` | 117 | 83 | 0 | 15 | 58 | 59 | 36 | 90 | 89 |
| `calculate` | 1348 | 235 | 35 | 866 | 187 | 183 | 66 | 275 | 345 |
| `database` | 207 | 4 | 31 | 161 | 1 | 1 | 3 | 4 | 4 |
| `extensions` | 522 | 169 | 9 | 312 | 183 | 193 | 2 | 199 | 200 |
| `filters` | 39 | 10 | 0 | 29 | 10 | 10 | 0 | 10 | 10 |
| `gravity` | 11 | 4 | 0 | 0 | 8 | 6 | 0 | 8 | 8 |
| `imaging` | 256 | 59 | 1 | 122 | 69 | 70 | 21 | 73 | 104 |
| `kernels` | 100 | 32 | 11 | 50 | 31 | 31 | 1 | 35 | 35 |
| `log` | 11 | 3 | 3 | 5 | 3 | 3 | 0 | 3 | 3 |
| `orm` | 80 | 23 | 1 | 40 | 4 | 4 | 18 | 22 | 23 |
| `plot` | 90 | 32 | 0 | 44 | 31 | 32 | 7 | 33 | 37 |
| `products` | 16 | 16 | 0 | 0 | 15 | 12 | 1 | 16 | 16 |
| `snapshots` | 25 | 3 | 0 | 21 | 2 | 2 | 0 | 3 | 3 |
| `sql` | 49 | 9 | 3 | 36 | 5 | 5 | 2 | 9 | 9 |
| `sublink` | 11 | 0 | 0 | 3 | 7 | 5 | 1 | 8 | 8 |
| `transforms` | 11 | 4 | 0 | 6 | 4 | 4 | 0 | 4 | 4 |
| `util` | 57 | 9 | 0 | 29 | 10 | 12 | 3 | 9 | 10 |
| `viz` | 163 | 56 | 0 | 79 | 46 | 42 | 13 | 59 | 59 |
| **Σ** | 3114 | 752 | 94 | 1818 | 675 | 675 | 174 | 861 | 968 |

| Role | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `calculator` | 3 | 3 | 0 | 0 | 3 | 3 | 0 | 3 | 3 |
| `class` | 162 | 76 | 26 | 41 | 45 | 33 | 18 | 72 | 82 |
| `configuration` | 8 | 6 | 0 | 0 | 5 | 2 | 2 | 6 | 6 |
| `enum` | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 7 |
| `exception` | 12 | 12 | 0 | 0 | 0 | 0 | 7 | 12 | 12 |
| `filter` | 14 | 13 | 0 | 1 | 13 | 13 | 0 | 13 | 13 |
| `function` | 606 | 296 | 56 | 207 | 293 | 297 | 0 | 292 | 316 |
| `interface` | 26 | 23 | 1 | 2 | 4 | 9 | 2 | 16 | 23 |
| `measurement` | 83 | 82 | 0 | 1 | 77 | 82 | 0 | 82 | 82 |
| `method` | 1541 | 0 | 0 | 1209 | 146 | 136 | 0 | 103 | 155 |
| `pipeline` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `post` | 32 | 24 | 0 | 0 | 30 | 32 | 0 | 32 | 32 |
| `postprocessor` | 45 | 45 | 0 | 0 | 45 | 45 | 1 | 45 | 45 |
| `property` | 351 | 0 | 0 | 313 | 0 | 10 | 0 | 19 | 25 |
| `record` | 192 | 134 | 11 | 44 | 7 | 6 | 121 | 128 | 135 |
| `result` | 25 | 24 | 0 | 0 | 0 | 0 | 23 | 24 | 25 |
| `transform` | 6 | 6 | 0 | 0 | 6 | 6 | 0 | 6 | 6 |
| **Σ** | 3114 | 752 | 94 | 1818 | 675 | 675 | 174 | 861 | 968 |

### Distinct definitions with a shared export name

- `pynbodyext.extensions.image_posts.morphology.ImageClumps` · `pynbodyext.extensions.postprocessors.clumps.ImageClumps`
- `pynbodyext.extensions.image_posts.morphology.Isophote` · `pynbodyext.imaging.image.isophote_profile.Isophote`
- `pynbodyext.plot.panels.layers.Panel` · `pynbodyext.viz.layers.Panel`
- `pynbodyext.plot.panels.layout.PanelGrid` · `pynbodyext.viz._panels.PanelGrid`
- `pynbodyext.database.study.StudyPersistenceError` · `pynbodyext.orm.study.StudyPersistenceError`
- `pynbodyext.plot.panels.partition.partition` · `pynbodyext.viz._panels.partition`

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
