# TASK-0019 · Organize scientific source modules and preserve public contracts

[简体中文](zh-CN.md) · [Decision](../../adr/0061-scientific-source-layout.md) · [Verification](handoff.md)

## Goal

Make the owners of scientific functions easier to find. At d43a4b8, 72 Python files sit directly in properties and 62 in calculate/bins. Several measurements obtain unit conversion through gas column density. Preserve existing callers, numerical definitions, storage and optional imports.

## Acceptance criteria

- [ ] P0. Capture exports, callable signatures, recipe replay, registry and numerical baselines before moving code.
- [ ] P1. Import shared array validation directly and separate environment measurements from shared geometry.
- [ ] P2. Separate Cartesian projection geometry, SPH internals and scientific bin kernels from query orchestration.
- [ ] P3. Organize property measurements by domain, starting with catalogues. Keep public and historical imports, typed records and discovery routes.
- [ ] P4. Group interactive controllers and share the grid writer with the product layer.
- [ ] P5. Check dependency direction, source navigation, fresh imports and migration parity. Update both guide languages and run repository checks and full tests.

## Verification

Compare against the same native build, snapshot and numerical inputs. Verify typed restoration, full hashes, units, packaged discovery and cold imports. Submit calculator and import changes for human review.
