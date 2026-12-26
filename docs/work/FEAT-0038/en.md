# FEAT-0038 · Compare galaxy populations, structure, chemistry and assembly histories

[中文](zh-CN.md) · [Verification](handoff.md)

## Goal

Compare galaxies at fixed sample selection and in a common physical frame. Reuse existing scientific calculators, filters, bins, detached Study tables and particle trajectories. Keep the database, execution model, native code and dependencies unchanged.

## Acceptance criteria

- [x] Draw reproducible stratified samples and match controls with explicit selection limits, scales, object identities, reuse policy and missing outcomes.
- [x] Measure periodic neighbour distances, counts, more massive companions, mass ratios and isolation. Check different target and reference samples against direct distances in three dimensions and finite-depth projected cylinders.
- [x] Compute mass functions, conditional percentiles, offsets from a specified star-forming sequence, quenched fractions and profile stacks with valid denominators and units. Distinguish missing data and true zeros.
- [x] Fit ellipsoidal shells with convergence diagnostics. Measure co-rotating kinetic support relative to an explicit axis. Verify rotated ellipsoids and counter-rotation.
- [x] Measure element budgets, enrichment contributions, number ratios, relative abundances and radial gradients. Check independent sums, solar composition and element transport.
- [x] Recover main-branch assembly intervals and peak properties, first entry through moving boundaries, delay bounds and pre-entry thermal history. Keep gaps and censoring explicit.

## Verification

Use independent numerical references, analytical cases, local snapshot data, saved tables, recipe replay and the full regression suite. Check mass-binned profile stacks against directly combined totals and weighted means on coarser grids. See the [usage guide](../../galaxy_populations.md).

## Outcome

The [population examples](../../galaxy_populations.md) cover matching, structure, chemistry and assembly histories.

[PR #77](https://github.com/wx-ys/pynbody-extras/pull/77) merged on 2026-12-20 (`14ebd3e`). [Verification](handoff.md)
