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
- [x] Support the compact cubic spline and Plummer softening laws for direct sums
  and cylindrical sampling. Preserve the kernel and its length convention on replay
  and compare spatial potential differences to those stored at stellar positions.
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
- [x] Compare two maps in matched axes and tracer order. Preserve the raw frequency
  changes and flag reciprocal exchanges between repeated measurements.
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

| Selection | Spherical cusp, outer | Spherical cusp, inner | Cylindrical, outer | Cylindrical, inner |
| --- | --- | --- | --- | --- |
| A | 4.30 / 9.75 | 227 / 1519 | 1.47 / 4.08 | 0.024 / 0.470 |
| B | 5.16 / 17.25 | 196 / 1464 | 0.39 / 1.70 | 0.011 / 0.120 |

The spherical fit used orders 8 and 4, the default scale and no particle
softening. Also tested a cored basis, higher orders and separate component
fits. Errors depended on scale and region. For the orbit tests use the
direct-sampled cylindrical field with 73 radial and 85 height knots up to
40 kpc, 32 azimuths and modes through 8. Its softening matches the reference.
The comparison includes differences in smoothing conventions. Small direct
forces near the centre also magnify relative errors. Sampling the same grid
with a tree opening angle of 0.2 gave inner P95 errors of 3.92% and 8.19%.
Check the derivative even if the potential looks smooth.

### Independent check with stellar potential values

For each selection, exclude the orbit tracers and choose 2,560 other stars
between 0.25 and 20 kpc. Estimate a single additive constant as the median
model minus stored potential on 512 stars. On the other 2,048 stars, divide
the absolute residuals by the P90 minus P10 span of their stored potentials.
These percentages measure spatial variation. They are distinct from the
acceleration errors above.

| Selection | Direct Plummer | Cylindrical Plummer | Direct grouped cubic spline |
| --- | --- | --- | --- |
| A | 0.85 / 2.11 | 0.85 / 2.08 | 0.36 / 1.38 |
| B | 0.13 / 3.34 | 0.13 / 3.34 | 0.085 / 0.21 |

The last column uses softening classes from the snapshot parameters and
support radii 2.8 times each class length. The stellar length is 0.295 kpc.
This approximation ignores adaptive gas softening. Changing only the kernel
at the original 0.25 kpc equivalent length gave P95 residuals of 2.07% and
3.37%. Both kernel and length matter.

### Orbit and frequency checks in the Plummer field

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

In the one cadence mismatch, the two leading y lines exchanged rank at
266 and 408 km/s/kpc. Their fitted amplitudes differed by less than 0.05%.
The raw fractional change of 34.8% is retained with a possible switch flag.
Also compare three tracers per group over 32 Myr with a direct integration
using the same fourth-order method and 0.125 Myr step. The largest position
difference over these nine short checks was 10.7 pc.

Varying the pattern speed by ±0.58 km/s/kpc at fixed initial conditions
left 43 of 96 rotating orbits within 1% at both speeds. One nominal
x1-related candidate dropped below the circulation cut at the lower
speed, even though all three lines changed by less than 0.1%.

Many orbits enter the softening scale. The cutout excludes external mass
and rigid rotation omits evolution. These small selected samples test the
workflow and cannot establish family fractions or a bar length.
