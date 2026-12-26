# BUG-0022 · Preserve units and precision in binned measurements

[中文](zh-CN.md) · [Verification](handoff.md)

## Problem

Two equal-weight speeds of 0 and 100 km/s have a population dispersion of 50 km/s. Changing the input to kpc/yr returns zero after conversion back. At the same position, two SPH particles at 500 and 500.1 km/s give 0.125 instead of 0.05 km/s. A velocity squared still carries velocity units. An empty shell invalidates all subsequent enclosed masses.

## Acceptance criteria

- [x] Compute population dispersion from weighted deviations within each bin or kernel footprint. Check unit changes, large offsets, missing support and zero weight.
- [x] For one-dimensional enclosed mass only, empty bins contribute zero. Keep missing measurements in occupied bins visible.
- [x] Apply pynbody units to transformed particle values before reduction. Absolute values retain units. Logs use the numerical value relative to one current input unit and produce a dimensionless value.
- [x] Apply explicit sum weights exactly once, including their units, in both ordinary and SPH queries. Normalized statistics retain the units of the transformed field.
- [x] Verify measured fields on indexed views, empty bins, recipe replay and detached grids. Preserve pinned historical results.

## Scope

Use the existing bin engine and pynbody unit arithmetic. No new runtime dependency, database migration, image registration or new analysis module.

## Decision

Both paths use pynbody's square and square-root operations on particle data before reducing plain float arrays. Ordinary and SPH dispersions measure deviations from the local mean around a representative particle. SPH reuses the quantile neighbour pairs in blocks of complete rows. A crowded row can exceed the target pair budget. The extra work avoids subtracting nearly equal single-precision maps.

As in [the measured grid contract](../../../pynbodyext/calculate/REFERENCE.md#replay-and-measured-bin-grids-adr-025), a stored grid is a snapshot. Grids with nonempty `active` lists include `bin_query_version=1` so that stored measurements cannot mask the fixes, including inside a Pipeline. Rebuild eager recipes from their constructors. Bare axes keep their original keys. Refresh manually saved lazy fields on the particles and save a new version. Historical receipts retain their original data. See [verification](handoff.md).

## Outcome

Binned dispersion, transformed units and cumulative mass now have regression coverage.

[PR #73](https://github.com/wx-ys/pynbody-extras/pull/73) merged on 2026-12-20 (`6087a71`). [Verification](handoff.md)
