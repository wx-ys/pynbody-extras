# FEAT-0034 · Measure gas transport, spin changes and self-binding

[中文](zh-CN.md) · [Verification](handoff.md)

## Goal

Measure exchange of material and energy, compare the rotation of stellar, gas and dark matter components, and test whether a selected system has negative total energy. Preserve enough information to interpret the result after the particles and database are closed.

## Acceptance criteria

- [x] Compute signed mass, metal mass and kinetic energy rates by radial shell and temperature phase. Check phase sums, inflow plus outflow, shell boundaries, transverse motions and physical units against independent sums and the existing scalar estimator.
- [x] Measure total and specific angular momentum, the angle to a reference and the retrograde mass fraction. Allow a reference and a target from different families in the same frame. Include radial profiles with empty and counter-rotating shells.
- [x] Compare adjacent recorded branch spins in chronological order. Retain gaps and failed measurements as unknown intervals. Test strict angle thresholds, snapshot spacing and a detached table.
- [x] Measure isolated self-potential energy, kinetic energy relative to the bulk velocity and optional gas internal energy. Verify the total and its sign against a two-body solution, a boosted frame and independent potential evaluations.
- [x] Check calculator signature replay, stored values, family and indexed views, units and input validation. Exercise the existing public contracts and full suite.

## Design

Use existing property dependencies and filters within a common coordinate frame. Keep particle calculations independent of the database. Compare spin directions on the detached timeline defined by [ADR-027](../../adr/0027-study-timeline-and-batches.md). Keep the current recipe and table formats. No new dependency, solver, schema or execution layer.

The user chooses the aperture and specifies the frame. No implicit recentering, periodic wrapping or cosmological expansion correction. The energy sign is a diagnostic of the selected ensemble. It cannot identify individual escaping particles or establish virial equilibrium.

## Outcome

[PR #74](https://github.com/wx-ys/pynbody-extras/pull/74) merged on 2026-12-20 (`d84b6ef`). [Verification](handoff.md)

The [examples](../../galaxy_diagnostics.md) combine `RadialTransport`,
`SpinProfile` and `SelfBinding` in a Pipeline. For branch histories use
`spin_flips` on a saved `AngMomVec` or integrated spin column.
The [handoff](handoff.md) records the regression evidence and scope.
