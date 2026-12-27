# FEAT-0083: Smooth snapshot potentials, orbit integration and frequency maps

## Context

Issue #162 requests reusable forces and numerical test-particle orbits from one snapshot.
The existing gravity solver provides a direct reference. Particle tracks across snapshots
answer a different question about recorded evolution.

## Goal

Give a centred selection a detached, reusable gravitational field. Follow tracers in that
field, measure orbital lines and separate numerical checks from candidate family labels.

## Expected behavior

Expose a short array workflow and composable calculators. Preserve physical units,
input order, sampling, reference frames and coefficients on replay.

## Non-goals

Evolution between snapshots, automatic centring, estimates of a live pattern speed,
and proof of chaos or trapping in a periodic orbit family.

## Acceptance criteria

- [ ] Fit a spherical basis expansion and cylindrical harmonic splines. Save, validate,
  reload and combine components. Compare gradients, analytic profiles and direct forces.
- [ ] Offer a finite-density core as well as a central cusp. Check the two
  radial normalizations independently and test inner forces separately from the outer sample.
- [ ] Integrate static and rigidly rotating fields on uniform output times. Record the
  timestep, energy, angular momentum, Jacobi integral and conservation errors.
- [ ] Check an adaptive eighth-order option on difficult pericentre passages. Preserve
  uniform frequency sampling, record accepted internal steps and flag large invariant
  errors before assigning families. Compare accelerated field evaluation to the
  independent array implementation at regular and singular coordinates.
- [ ] Recover signed complex and real off-grid lines with NAFF. Report Cartesian maps,
  split-window changes and low-order resonances, including unmeasurable axes.
- [ ] Distinguish a possible exchange in line rank from the reported drift. Keep
  both sets of lines for inspection. Support a planar frequency plot when z is unresolved.
- [ ] Offer conservative box, tube and x1-related candidates separately from frequencies.
  Permit a measured bar angle relative to the fitted axes without rotating the field twice.
- [ ] Exercise calculator replay, portable storage and a local cosmological zoom-in.
  Provide bilingual instructions and a reproducible example without source data.

## Design notes

Keep particle reads and configuration in providers. Share numerical kernels and use
the established Measurement record protocol. Retain a force interface independent of
how the field was constructed. Document conventions and limitations in the decision.

## Test plan

Use known coefficients, finite differences including the symmetry axis, step refinement,
reversal and an independent integration reference. Test mixtures of lines and drifting
signals. Compare fits on common held-out targets before interpreting frequency maps.

## Open questions

Which order and scale work best for each mass component and radial range?
