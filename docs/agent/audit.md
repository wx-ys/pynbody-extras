# Public API audit

[简体中文](audit.zh-CN.md) · [Navigation](README.md) · [Inventory](inventory.csv) · [Registered operations](registries.json)

## Main findings at TASK-0016

The 674 distinct exported Python classes and routines comprise 414 classes and 260 functions.
Among these, 39 lacked an authored docstring (24 calculation, 13 ORM, 2 SQL), 242 had
one line and 65 had a standard Examples section. Phase the work by role. A missing
example for a user operation matters more than a missing formula on a configuration type.

`properties.__all__` exposes 225 names. The pilot raised standard Examples coverage
from 10 to 15 in that namespace. Its five other documented entries belong to
`calculate`, profile methods and `properties.generic`. The [pilot guide](bars.md)
compares estimators and demonstrates why a shared task label is insufficient for selection.

## How to read the evidence

Count routes separately from definitions. For example, `calculate` lists 162 names for
160 records. `Clumps` and `ImageClumps` share an object, as do `Scope` and `TransformScope`.
The two packages exposing `ImageClumps` implement different contracts. Read the full
path and role. When a submodule and a function share a path, resolve a public call by
`exports` and use `import_module` to inspect the module.

The [CSV](inventory.csv) contains one row per source module, exported object, additional
candidate or member. The tables below exclude modules, values and type aliases.
They describe current source after the pilot. An area is the defining package, so
a re-export can contribute to a different area's count.

- **export** covers `__all__` in every non-private module, including conditional native
  and lazy names, plus root `__version__`, `logger`, `disclose`, `Database` and `StudyTable`.
  Group package classes and routines by defining module and qualified name. List
  value and type-alias bindings per path. These can refer to the same value.
- **candidate** covers directly defined public-spelling functions and classes in
  non-private modules without `__all__`, such as `sublink.SubLinkTree`. **unlisted**
  covers remaining such definitions in modules with explicit exports. Neither makes
  a promise of API support. Check the package guide before recommending a route.
- **member** counts Python methods and properties once per declaring owner, including
  private mixins used by public classes. Include `__call__`, `__getitem__`, `__iter__`,
  `__enter__` and `__exit__` for user operations. An assigned alias keeps its own row
  and points at `implemented_by`. The 107 bindings of the same declarative dependency
  helper illustrate why missing member docs cannot be counted as independent fixes.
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

343 modules · 1253 export paths · 731 export records · 350 candidates · 38 unlisted · 1739 members

| Scope | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `candidate` | 350 | 0 | 98 | 208 | 1 | 0 | 2 | 0 | 1 |
| `export` | 675 | 675 | 39 | 242 | 104 | 64 | 3 | 30 | 66 |
| `member` | 1739 | 0 | 822 | 685 | 81 | 74 | 0 | 9 | 68 |
| `unlisted` | 38 | 0 | 4 | 26 | 2 | 2 | 0 | 0 | 0 |
| **Σ** | 2802 | 675 | 963 | 1161 | 188 | 140 | 5 | 39 | 135 |

| Source area | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `_disclosure` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `calculate` | 1464 | 261 | 534 | 685 | 66 | 40 | 1 | 14 | 45 |
| `database` | 204 | 4 | 104 | 89 | 1 | 0 | 0 | 0 | 0 |
| `filters` | 39 | 10 | 26 | 5 | 6 | 0 | 0 | 0 | 0 |
| `gravity` | 11 | 4 | 0 | 0 | 8 | 6 | 0 | 3 | 7 |
| `imaging` | 203 | 52 | 9 | 93 | 49 | 48 | 1 | 2 | 51 |
| `log` | 11 | 3 | 6 | 2 | 3 | 0 | 0 | 0 | 0 |
| `orm` | 80 | 23 | 20 | 36 | 1 | 0 | 0 | 0 | 0 |
| `plot` | 88 | 32 | 6 | 45 | 23 | 24 | 0 | 0 | 13 |
| `properties` | 449 | 217 | 211 | 67 | 20 | 17 | 1 | 19 | 15 |
| `sql` | 49 | 9 | 24 | 24 | 1 | 0 | 0 | 0 | 0 |
| `sublink` | 11 | 0 | 3 | 8 | 0 | 0 | 0 | 0 | 0 |
| `transforms` | 11 | 4 | 4 | 2 | 4 | 0 | 0 | 0 | 0 |
| `util` | 50 | 9 | 1 | 26 | 5 | 4 | 2 | 0 | 2 |
| `viz` | 131 | 46 | 15 | 79 | 0 | 0 | 0 | 0 | 1 |
| **Σ** | 2802 | 675 | 963 | 1161 | 188 | 140 | 5 | 39 | 135 |

| Role | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `calculator` | 3 | 3 | 0 | 0 | 2 | 0 | 0 | 0 | 3 |
| `class` | 155 | 71 | 41 | 68 | 9 | 0 | 2 | 3 | 7 |
| `configuration` | 8 | 6 | 0 | 2 | 4 | 0 | 0 | 0 | 0 |
| `enum` | 7 | 7 | 0 | 6 | 0 | 0 | 0 | 1 | 0 |
| `exception` | 12 | 12 | 0 | 10 | 0 | 0 | 0 | 0 | 0 |
| `filter` | 14 | 13 | 0 | 6 | 6 | 0 | 0 | 0 | 0 |
| `function` | 495 | 261 | 66 | 199 | 53 | 49 | 0 | 2 | 31 |
| `interface` | 26 | 23 | 3 | 13 | 1 | 0 | 0 | 1 | 0 |
| `measurement` | 75 | 74 | 0 | 8 | 18 | 14 | 0 | 17 | 12 |
| `method` | 1414 | 0 | 679 | 523 | 81 | 70 | 0 | 8 | 61 |
| `pipeline` | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| `post` | 29 | 22 | 9 | 18 | 1 | 1 | 0 | 1 | 1 |
| `postprocessor` | 33 | 33 | 3 | 25 | 2 | 2 | 0 | 1 | 2 |
| `property` | 325 | 0 | 143 | 162 | 0 | 4 | 0 | 1 | 7 |
| `record` | 182 | 126 | 18 | 112 | 5 | 0 | 1 | 1 | 8 |
| `result` | 17 | 17 | 1 | 7 | 1 | 0 | 2 | 3 | 3 |
| `transform` | 6 | 6 | 0 | 2 | 4 | 0 | 0 | 0 | 0 |
| **Σ** | 2802 | 675 | 963 | 1161 | 188 | 140 | 5 | 39 | 135 |

### Distinct definitions with a shared export name

- `pynbodyext.calculate.bins.images.ImageClumps` · `pynbodyext.properties.clumps.ImageClumps`
- `pynbodyext.plot.panels.layers.Panel` · `pynbodyext.viz.layers.Panel`
- `pynbodyext.plot.panels.layout.PanelGrid` · `pynbodyext.viz._panels.PanelGrid`
- `pynbodyext.database.study.StudyPersistenceError` · `pynbodyext.orm.study.StudyPersistenceError`
- `pynbodyext.plot.panels.partition.partition` · `pynbodyext.viz._panels.partition`

### Functions sharing a path with a submodule

- `pynbodyext.imaging.volume.render` → `pynbodyext.imaging.volume.render.render`
- `pynbodyext.plot.panels.partition` → `pynbodyext.plot.panels.partition.partition`
- `pynbodyext.properties.surface_transport` → `pynbodyext.properties.surface_transport.surface_transport`
- `pynbodyext.properties.velocity_spectrum` → `pynbodyext.properties.velocity_spectrum.velocity_spectrum`

<!-- /api-audit -->

## Dynamic operations and next fixes

[Registry evidence](registries.json) covers the defaults after loading calculate and
properties in isolation. It separates 93 suggested fields from 71 hidden definitions,
17 scientific query factories, 11 statistic matchers, 5 transforms and 31 Post IDs.
Three image views expose processing, display and Post operations. The query grammar
permits more combinations. Visibility, axis compatibility, live
data availability and replayability are separate checks. Keep `image.smooth` and
`volume.smooth` distinct. Test plugins and arbitrary user registrations are out of scope.

1. **Prioritize choices that change the science.** Extend the [bar pilot](bars.md)
   to the gravity selection in Toomre Q and the difference between a signed scalar
   flux and a phase-resolved transport. Check empty and masked inputs and units.
2. **Fix reusable entry points before internal helpers.** In `calculate`, `Fit`,
   `ProfilePlan` and `CurveJob` need source descriptions. Describe required columns
   and stored-value limitations once per implementation. Include the result status.
3. **Make side effects visible.** Distinguish `Database` reads from writes and
   explain snapshot and recovery semantics for stores before exposing autonomous actions.
   Keep result records and configuration types out of the callable shortlist.

## Reproduce

Use the pinned Python 3.11 full development environment, including the compiled native
extension and SQLAlchemy. Importing all public modules is confined to the audit process.
Run the commands below from the repository root. Omit `--check` to regenerate. Review
the CSV and both generated table regions together. The inventory includes declarations,
not a numerical validation of every operation.

```sh
uv run --no-sync python scripts/audit_api.py --check
uv run --no-sync python scripts/audit_registries.py --check
uv run --no-sync python scripts/build_disclosure.py --check
uv run --no-sync python -m pytest -q tests/test_api_audit.py tests/test_registry_audit.py
```
