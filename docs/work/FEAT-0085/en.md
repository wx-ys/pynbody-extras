# FEAT-0085: Gravitational torques and angular momentum budgets

## Context

A galaxy can exchange angular momentum with its surroundings through both forces
and the passage of matter. A torque on today's inner disc and a change measured
on yesterday's inner-disc stars answer different questions. This specification
covers individual particles, arbitrary source and target groups and time series.

## Goal

Measure signed gravitational torques and audit angular momentum changes with
explicit physical units, membership, origins, boundary and sampling conventions.

## Expected behavior

Use the current selection for every input. Resolve filters and field models in
the Calculator DAG. Keep downstream spatial reductions and timeline calculations
usable on detached measurements. Preserve both vector results and provenance.

## Non-goals

Solving a cosmological periodic potential, identifying orbital resonances from a
map, reconstructing a simulation's force history from sparse outputs or assigning
a residual to a physical mechanism.

## Acceptance criteria

- [ ] Resolve families, filtered and explicitly selected groups. Retain acceleration,
  specific torque, mass-weighted torque, totals and signed projections. Check
  profiles and non-square maps against the same particles.
- [ ] Share direct and tree force paths with exact row exclusion and symmetric
  pair softening. Define compact wrapping and minimum-image limits. Allow smooth
  potential contributions with explicit restrictions on self and reciprocal tests.
- [ ] Measure rectangular exchange matrices, overlap and completeness. Test raw
  antisymmetry, self torque and solver errors independently. Avoid quadratic
  working memory in particle counts.
- [ ] Follow fixed integer IDs and spatial selections across irregular times.
  Separate changes in mass, observed membership, surface transport and frame.
  Prevent duplicate counting and preserve absent rows and missing epochs.
- [ ] Distinguish snapshot rates, quadrature and supplied time-integrated impulses.
  Report coverage and unassigned residuals. Include pressure and magnetic tractions
  when supported and test the orientation and motion of boundaries.
- [ ] Check units, translations, rotations, replay, portable result storage, real
  snapshots, bilingual guidance and a reproducible example.

## Design notes

See [ADR-075](../../adr/0075-angular-momentum.md). Keep the existing solver,
parameter resolver, surface sampling, identifier matching and result codecs.

## Test plan

Use a two-body oracle, independently softened sums, an axisymmetric field and
rotated copies. Compare the fully opened tree with direct sums. Vary tree accuracy
and time sampling. Test ID loss, changing mass, a translating and rotating frame,
an oriented closed surface and explicit gaps. Run the standard checks and full suite.
