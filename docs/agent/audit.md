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

## Coverage after TASK-0017

The five actions now include [worked combinations](workflows.md) and
[family-level guidance](topics.json). The public surface gained `disclose`
after the baseline above. All 225 names on the properties index provide
examples, output contracts and related operations. Check the current export
row for package-wide coverage. Members, candidates and unlisted objects are
tracked separately. A class example does not count as a method example.

## How to read the evidence

Count routes separately from definitions. For example, `calculate` lists 162 names for
160 records. `Clumps` and `ImageClumps` share an object, as do `Scope` and `TransformScope`.
The two packages exposing `ImageClumps` implement different contracts. Read the full
path and role. When a submodule and a function share a path, resolve a public call by
`exports` and use `import_module` to inspect the module.

The [CSV](inventory.csv) contains one row per source module, exported object, additional
candidate or member. The tables below exclude modules, values and type aliases.
They describe the current source. An area is the defining package, so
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

562 modules · 1563 export paths · 742 export records · 338 candidates · 60 unlisted · 1767 members

| Scope | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `candidate` | 338 | 0 | 83 | 206 | 2 | 1 | 3 | 2 | 3 |
| `export` | 686 | 686 | 0 | 0 | 448 | 445 | 156 | 637 | 686 |
| `member` | 1767 | 0 | 0 | 1422 | 117 | 115 | 0 | 94 | 153 |
| `unlisted` | 60 | 0 | 19 | 33 | 2 | 2 | 0 | 0 | 0 |
| **Σ** | 2851 | 686 | 102 | 1661 | 569 | 563 | 159 | 733 | 842 |

| Source area | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `_disclosure` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `calculate` | 1373 | 244 | 54 | 881 | 173 | 163 | 66 | 248 | 320 |
| `database` | 207 | 4 | 31 | 161 | 1 | 1 | 3 | 4 | 4 |
| `extensions` | 470 | 161 | 9 | 270 | 154 | 164 | 2 | 173 | 173 |
| `filters` | 39 | 10 | 0 | 29 | 10 | 10 | 0 | 10 | 10 |
| `gravity` | 11 | 4 | 0 | 0 | 8 | 6 | 0 | 8 | 8 |
| `imaging` | 204 | 52 | 1 | 82 | 64 | 66 | 17 | 64 | 95 |
| `log` | 11 | 3 | 3 | 5 | 3 | 3 | 0 | 3 | 3 |
| `orm` | 80 | 23 | 1 | 40 | 4 | 4 | 18 | 22 | 23 |
| `plot` | 89 | 32 | 0 | 44 | 30 | 31 | 7 | 32 | 36 |
| `properties` | 79 | 74 | 0 | 0 | 49 | 46 | 27 | 79 | 79 |
| `sql` | 49 | 9 | 3 | 36 | 5 | 5 | 2 | 9 | 9 |
| `sublink` | 11 | 0 | 0 | 3 | 7 | 5 | 1 | 8 | 8 |
| `transforms` | 11 | 4 | 0 | 6 | 4 | 4 | 0 | 4 | 4 |
| `util` | 53 | 9 | 0 | 25 | 10 | 12 | 3 | 9 | 10 |
| `viz` | 163 | 56 | 0 | 79 | 46 | 42 | 13 | 59 | 59 |
| **Σ** | 2851 | 686 | 102 | 1661 | 569 | 563 | 159 | 733 | 842 |

| Role | Total | Exported | Missing | One line | Parameters | Returns | Attributes | Notes | Examples |
|---|---|---|---|---|---|---|---|---|---|
| `calculator` | 3 | 3 | 0 | 0 | 2 | 2 | 0 | 3 | 3 |
| `class` | 158 | 74 | 26 | 44 | 43 | 32 | 18 | 65 | 75 |
| `configuration` | 8 | 6 | 0 | 0 | 5 | 2 | 2 | 6 | 6 |
| `enum` | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 7 |
| `exception` | 12 | 12 | 0 | 0 | 0 | 0 | 7 | 12 | 12 |
| `filter` | 14 | 13 | 0 | 1 | 13 | 13 | 0 | 13 | 13 |
| `function` | 512 | 268 | 61 | 145 | 248 | 250 | 0 | 245 | 269 |
| `interface` | 26 | 23 | 1 | 2 | 4 | 9 | 2 | 16 | 23 |
| `measurement` | 75 | 74 | 0 | 1 | 69 | 74 | 0 | 74 | 74 |
| `method` | 1439 | 0 | 0 | 1131 | 117 | 105 | 0 | 77 | 130 |
| `pipeline` | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| `post` | 29 | 22 | 3 | 4 | 22 | 22 | 0 | 22 | 22 |
| `postprocessor` | 33 | 33 | 0 | 0 | 32 | 32 | 1 | 32 | 33 |
| `property` | 328 | 0 | 0 | 291 | 0 | 10 | 0 | 17 | 23 |
| `record` | 183 | 127 | 11 | 42 | 7 | 6 | 114 | 121 | 128 |
| `result` | 17 | 17 | 0 | 0 | 0 | 0 | 15 | 16 | 17 |
| `transform` | 6 | 6 | 0 | 0 | 6 | 5 | 0 | 6 | 6 |
| **Σ** | 2851 | 686 | 102 | 1661 | 569 | 563 | 159 | 733 | 842 |

### Distinct definitions with a shared export name

- `pynbodyext.extensions.image_posts.morphology.ImageClumps` · `pynbodyext.extensions.postprocessors.clumps.ImageClumps`
- `pynbodyext.plot.panels.layers.Panel` · `pynbodyext.viz.layers.Panel`
- `pynbodyext.plot.panels.layout.PanelGrid` · `pynbodyext.viz._panels.PanelGrid`
- `pynbodyext.database.study.StudyPersistenceError` · `pynbodyext.orm.study.StudyPersistenceError`
- `pynbodyext.plot.panels.partition.partition` · `pynbodyext.viz._panels.partition`

### Functions sharing a path with a submodule

- `pynbodyext.properties.surface_transport` → `pynbodyext.extensions.postprocessors.surface_transport.surface_transport`
- `pynbodyext.properties.velocity_spectrum` → `pynbodyext.extensions.postprocessors.velocity_spectrum.velocity_spectrum`
- `pynbodyext.imaging.volume.render` → `pynbodyext.imaging.volume.render.render`
- `pynbodyext.plot.panels.partition` → `pynbodyext.plot.panels.partition.partition`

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
2. **Review operations on returned objects.** `Fit`, `ProfilePlan` and `CurveJob`
   now have checked examples. Prioritize member-level descriptions for methods
   whose inputs, stored values or failure states differ from the class contract.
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
