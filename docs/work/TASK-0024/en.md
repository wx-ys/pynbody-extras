# TASK-0024 · Isolate host discovery and explicitly import scientific calculators

[简体中文](zh-CN.md) · [ADR-066](../../adr/0066-explicit-calculators.md) · [Handoff](handoff.md)

The approved import audit found that an unrelated broken calculation could block even a count recipe or a field conversion. Preserve scientific definitions and explicit historical imports. Domain tags remain out of scope.

## Acceptance criteria

- [x] P0. Preserve bc1a0cb imports, scientific outputs, Python objects and saved recipes.
- [x] P1. Load independent calculators explicitly, discover host extensions on demand.
- [x] P2. Isolate structural operations, cold registration and family validation.
- [x] P3. Keep public exports lazy and restore old keys without broad imports.
- [x] P4. Separate host interfaces, expose field operations and make image views independent of import order.
- [x] P5. Migrate remaining particle and single-source science classes out of properties.
- [x] P6. Share calculations and validation without dependencies on sibling providers.
- [x] P7. Narrow bin inputs and keep detached analyses independent of live measurements.
- [x] P8. Check typing, paired documentation, distributions and the complete suite.

## Implementation and compatibility

The [authoring guide](../../../pynbodyext/extensions/README.md) lists the six discovery directories and two explicit calculator directories. The 81 concrete calculators that remained in `properties` now live in the latter two. They join 14 existing calculators there. Catalogue and history functions, records, data exchange and historical Python imports retain their existing entry points. New calculations do not need flat compatibility modules.

Shipped signatures and measurement records have a [generated owner table](../../../scripts/refresh_routes.py). Loading a known recipe can import a specific owner. New independent calculators register when explicitly imported. Adding a host operation needs one provider file. Rebuild the static catalogue when shipping changes. The legacy unregistered `PatternSpeed` and persistent `DehnenResult` keep their original identities.

The [particle input tests](../../../tests/test_bin_particle_inputs.py) cover the restricted view used by 74 grouped and 82 individual columns. It borrows selection and geometry, provides read-only membership views and allows access to declared columns. Explicit third-party raw callbacks still receive their original grid. The original snapshot remains available to kernels that measure particles.

The baseline was commit `bc1a0cb`. Checks compared 1,458 public routes, 1,762 member signatures, 13 pickled objects, 9 recipes, 40 numerical outputs and all 33,977 previously documented lookup paths. The numerical comparison used a deterministic 2,048-particle sample and checked unit, shape, dtype and bytes. It complements the data-backed suite and does not represent every scientific input.

Windows validation passed 7,458 fast tests, 7,529 unfiltered tests and 47 isolated installed-wheel tests. See the [verification log](handoff.md) for scope and limitations.
