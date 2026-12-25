# TASK-0023 · Discover scientific extensions by host

[简体中文](zh-CN.md) · [ADR-065](../../adr/0065-host-extensions.md)

## Scope

The maintainer reviewed the host-oriented design and chose option B, automatic discovery on first use of a family. Before this change a fresh calculation process could not replay a built-in PPV spectrum before importing properties. New files required changes to unrelated modules. Preserve scientific definitions and existing callers. Leave domain tags and external plugin installation out of scope.

## Acceptance criteria

- [x] P0. Compare exports, recipes, versions and numerical baselines against ceb257e.
- [x] P1. Record core, adapter and provider ownership and enforce directed imports.
- [x] P2. Discover package-local files per family. Verify cold starts, errors, overlapping names and replay.
- [x] P3. Separate profile, image and volume operations from their hosts.
- [x] P4. Discover scientific bin columns and factories. Preserve built-in statistics and axis semantics.
- [x] P5. Separate particle and single-source calculator extensions and share membership operations.
- [x] P6. Share numerical implementations without cross-family provider imports.
- [x] P7. Verify bilingual navigation, packaged discovery, typing, public imports, scientific parity and full tests.

## Validation

Exercise fresh processes, declared input columns, unsupported names, old recipe keys and detached products. Run both typing modes, the Makefile checks and the complete suite. See [handoff](handoff.md).

## Outcome

The [authoring guide](../../../pynbodyext/extensions/README.md) covers all eight directories. The final Windows suite passed 7,455 tests with 13 warnings. The release inventory, package contents, original scientific examples and old recipe identities were checked independently. Legacy property imports keep their compatibility aliases. New files are discovered on first use in a new process.
