# TASK-0019 · Organize scientific source modules and preserve public contracts

> **Compatibility update.** The import guarantees here describe PR #136. [ADR-067](../../adr/0067-framework-boundaries.md) subsequently retired migration-only aliases.

[简体中文](zh-CN.md) · [Decision](../../adr/0061-scientific-source-layout.md) · [Verification](handoff.md)

## Goal

Make the owners of scientific functions easier to find. At d43a4b8, 72 Python files sit directly in properties and 62 in calculate/bins. Several measurements obtain unit conversion through gas column density. Preserve existing callers, numerical definitions, storage and optional imports.

## Acceptance criteria

- [x] P0. Capture exports, callable signatures, recipe replay, registry and numerical baselines before moving code.
- [x] P1. Import shared array validation directly and separate environment measurements from shared geometry.
- [x] P2. Separate Cartesian projection geometry, SPH internals and scientific bin kernels from query orchestration.
- [x] P3. Organize property measurements by domain, starting with catalogues. Keep public and historical imports, typed records and discovery routes.
- [x] P4. Group interactive controllers and share the grid writer with the product layer.
- [x] P5. Check dependency direction, source navigation, fresh imports and migration parity. Update both guide languages and run repository checks and full tests.

## Source layout

The [measurement map](../../../pynbodyext/properties/AGENTS.md) links to seven domains. The
[bin map](../../../pynbodyext/calculate/bins/AGENTS.md) identifies shared projection geometry,
SPH operations and measurement kernels. [Interactive controls](../../../pynbodyext/viz/interactive/)
and [field serialization](https://github.com/wx-ys/pynbody-extras/blob/3be1a4f67b9c1481fe7f55474826c70bd5ef921d/pynbodyext/properties/_field_blocks.py) have separate owners.

| Directory | Direct Python implementations before | After |
| --- | ---: | ---: |
| properties | 72 | 20 |
| calculate/bins | 62 | 51 |
| viz | 24 | 21 |

These counts include package initializers. The package as a whole grew from 343 to
357 Python files. The 54 forwarding stubs in properties keep type checking for
existing flat imports. The [domain tests](../../../tests/test_property_domains.py)
verify module identity and the stubs against their source exports. The
[layout tests](../../../tests/test_scientific_layout.py) cover dependency direction
and historical record and pickle keys.

## Verification

Compare against the same native build, snapshot and numerical inputs. Verify typed restoration, full hashes, units, packaged discovery and cold imports. Submit calculator and import changes for human review.

## Local verification

On Windows, 6,980 fast tests and 7,051 full tests passed with SQLite and PostgreSQL.
The API comparison found no changes to the existing routes checked. The 189 benchmark
outputs and ten pairs of HDF5 files matched byte for byte. See the [verification log](handoff.md)
for coverage and warnings.

## Outcome

[PR #136](https://github.com/wx-ys/pynbody-extras/pull/136) implements
[issue #135](https://github.com/wx-ys/pynbody-extras/issues/135). Existing callers can
keep their imports. Use the domain paths for source navigation. See [ADR-061](../../adr/0061-scientific-source-layout.md)
for explicit reload and module lookup behavior. PR #136 merged at `3be1a4f`.
