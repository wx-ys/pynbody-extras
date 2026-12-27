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

- [x] Fit a spherical basis expansion and cylindrical harmonic splines. Save, validate,
  reload and combine components. Compare gradients, analytic profiles and direct forces.
- [x] Offer a finite-density core as well as a central cusp. Check the two
  radial normalizations independently and test inner forces separately from the outer sample.
- [x] Integrate static and rigidly rotating fields on uniform output times. Record the
  timestep, energy, angular momentum, Jacobi integral and conservation errors.
- [x] Check an adaptive eighth-order option on difficult pericentre passages. Preserve
  uniform frequency sampling, record accepted internal steps and flag large invariant
  errors before assigning families. Compare accelerated field evaluation to the
  independent array implementation at regular and singular coordinates.
- [x] Recover signed complex and real off-grid lines with NAFF. Report Cartesian maps,
  split-window changes and low-order resonances, including unmeasurable axes.
- [x] Measure signed azimuthal and radial lines from positions alone. Plot
  azimuthal and vertical lines relative to the radial line in the selected frame.
- [x] Distinguish a possible exchange in line rank from the reported drift. Keep
  both sets of lines for inspection and withhold family labels on a possible switch.
  Support a planar frequency plot when z is unresolved.
- [x] Offer conservative box, tube and x1-related candidates separately from frequencies.
  Permit a measured bar angle relative to the fitted axes without rotating the field twice.
- [x] Exercise calculator replay, portable storage and a local cosmological zoom-in.
  Provide bilingual instructions and a reproducible example without source data.

## Design notes

Keep particle reads and configuration in providers. Share numerical kernels and use
the established Measurement record protocol. Retain a force interface independent of
how the field was constructed. Document conventions and limitations in the decision.

## Test plan

Use known coefficients, finite differences including the symmetry axis, step refinement,
reversal and an independent integration reference. Test mixtures of lines and drifting
signals. Compare fits on common held-out targets before interpreting frequency maps.

## Local validation

Two centred, spin-aligned zoom-in selections A and B contained 115,496 and
2,144,873 sources within min(100 kpc, R200). Use the same sources for
direct sums with an assumed Plummer length of 0.25 kpc. Test 1,024
independent points at log-uniform radii from 1 to 20 kpc, half in the
disc plane and half isotropic. Also sample 32 directions at each of
12 radii from 0.04 to 1 kpc. The table shows median and 95th percentile
vector acceleration errors as a percentage of each direct force magnitude.

| Selection | Spherical cusp, outer | Cylindrical, outer | Cylindrical, inner |
| --- | --- | --- | --- |
| A | 4.30 / 9.75 | 1.47 / 4.08 | 0.024 / 0.470 |
| B | 5.16 / 17.25 | 0.39 / 1.70 | 0.011 / 0.120 |

The spherical fit used orders 8 and 4, the default scale and no particle
softening. Also tested a cored basis, higher orders and separate component
fits. Errors depended on scale and region. For the orbit tests use the
direct-sampled cylindrical field with 73 radial and 85 height knots up to
40 kpc, 32 azimuths and modes through 8. Its softening matches the reference.
The comparison includes differences in smoothing conventions.

Integrate 96 stellar tracers per group for 8,192 Myr. The two static samples
start at 2 < R < 10 kpc and |z| < 1 kpc. A separate sample in B starts at
0.5 < R < 3.5 kpc and |z| < 0.5 kpc. Rotate the entire field at a measured
34.67 km/s/kpc for this inner sample. Measure its frequencies in the frame
following the bar at an initial angle of 108.20°.

| Group | Along-track force error, median / P95 (%) | P95 of maximum relative invariant error | Tolerance repeat | Cadence repeat |
| --- | --- | --- | --- | --- |
| A static | 1.26 / 3.45 | 1.31e-7 | 96 | 96 |
| B static | 0.57 / 1.45 | 2.77e-6 | 85 | 96 |
| B rotating | 0.068 / 0.339 | 2.26e-7 | 67 | 95 |

Check gravity at nine equally spaced epochs per tracer. The baseline
uses DOP853, 2 Myr output, rtol 1e-10 and atol 1e-12. Check energy in static
fields and the Jacobi integral under rotation. The counts require all
three leading Cartesian lines to agree within 1%, requesting three terms
per signal. Loosen both tolerances tenfold for the first test. For the
second, subsample a single 1 Myr solution at 2 Myr.

Many orbits enter the softening scale. The cutout excludes external mass
and rigid rotation omits evolution. These small selected samples test the
workflow and cannot establish family fractions or a bar length.
