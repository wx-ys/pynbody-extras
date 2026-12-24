# TASK-0020 · Protect scientific results across inputs, units and analysis workflows

[简体中文](zh-CN.md) · [Decision](../../adr/0062-scientific-consistency.md) · [Verification](handoff.md)

## Scope and acceptance

The local audit of aeb507e found that a changed radial boundary could make two Pipeline outputs depend on their order. A partial load of a file containing 10 solar masses could replace the full result with 3. A change of energy units alone changed rotational support from 1 to 1e-6.

- [x] P0. Validate the live recipe before reuse or evaluation. Reject changed signed inputs or preserve a detached constructor snapshot. Keep partial file loads separate across the engine, stores and Database, preserving explicitly identified loaders and pinned results.
- [x] P1. Preserve physical units and missing samples across particle diagnostics, bin boundaries, tables, images and PSFs. Distinguish enclosed fractions from historical interpolation and document the scope of filters and transforms.
- [x] P2. Reuse shared axis and sightline logic, support reconstruction of numeric boundaries and align explicit band selection with scientific images. Preserve advanced adapters, existing estimators, saved data and optional dependency boundaries.
- [x] P3. Show one consistent, executable progression in both languages. Improve task lookup and explain how to opt into advanced controls.
- [x] P4. Compare alternate paths on the same data, test invalid inputs and rerun the local checks and complete suite.

## Validation

Start with failing regressions for the audit examples. Check both orderings, unit conversions, masks and unchanged controls. Preserve historical recipes where their definitions are unchanged. Record command outcomes and remaining limits in the handoff.

## Outcome

- P0. The engine, Database and sample rows validate and pin the input used for a lookup. Both branch orders give the same flux. Partial and full Tipsy loads retain 3 and 10 solar masses in either order. Construct a new calculator after changing a signed parameter.
- P1. Matched energies, annular selections, bin limits, scalar columns, masked images and pixel widths have unit and missing-data regressions. Supply a target unit for mixed scalar columns. Convert cosmological quantities while the snapshot is available.
- P2. The stellar and gas axes share their constructor. Single rays and SPH cameras share endpoint clipping. The number of property modules importing private radial machinery fell from 17 to 3. The remaining consumers actually need radial membership or spherical radii.
- P3. Both languages run the same [first analysis](../../../examples/first_analysis.py). It returns 100 solar masses, a discrete radius of 1 kpc and an 8 by 12 image. The historical radius remains available. Route search supports a small set of Chinese terms.
- P4. Regression tests compare the radius against binned inverse CDF and stellar photometry and compare five rotation-curve outputs across three entry points. The import audit retains all 1,438 export paths and finds no cycles during import. See the [handoff](handoff.md) for validation and remaining limits.

The expanded Windows suite passed all 7,273 tests including data, slow cases, SQLite and a temporary PostgreSQL instance. [PR #139](https://github.com/wx-ys/pynbody-extras/pull/139) contains the fixes and validation evidence.
