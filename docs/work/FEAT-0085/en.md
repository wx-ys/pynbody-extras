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

- [x] Resolve families, filtered and explicitly selected groups. Retain acceleration,
  specific torque, mass-weighted torque, totals and signed projections. Check
  profiles and non-square maps against the same particles.
- [x] Share direct and tree force paths with exact row exclusion and symmetric
  pair softening. Define compact wrapping and minimum-image limits. Allow smooth
  potential contributions with explicit restrictions on self and reciprocal tests.
- [x] Measure rectangular exchange matrices, overlap and completeness. Test raw
  antisymmetry, self torque and solver errors independently. Avoid quadratic
  working memory in particle counts.
- [x] Follow fixed integer IDs and spatial selections across irregular times.
  Separate changes in mass, observed membership, surface transport and frame.
  Prevent duplicate counting and preserve absent rows and missing epochs.
- [x] Distinguish snapshot rates, quadrature and supplied time-integrated impulses.
  Report coverage and unassigned residuals. Include pressure and magnetic tractions
  when supported and test the orientation and motion of boundaries.
- [x] Check units, translations, rotations, replay, portable result storage, real
  snapshots, bilingual guidance and a reproducible example.

## Design notes

See [ADR-075](../../adr/0075-angular-momentum.md). Keep the existing solver,
parameter resolver, surface sampling, identifier matching and result codecs.

## Test plan

Use a two-body oracle, independently softened sums, an axisymmetric field and
rotated copies. Compare the fully opened tree with direct sums. Vary tree accuracy
and time sampling. Test ID loss, changing mass, a translating and rotating frame,
an oriented closed surface and explicit gaps. Run the standard checks and full suite.

## Validation on physical cutouts

The [worked example](../../torque.md) needs no external data. It reproduces
a signed gas map, bin totals and a circular binary with an exact time integral.
The quarter-orbit trapezoid misses 21.46% of |ΔL| with one interval and 0.321%
with eight. Unit tests separately exercise recorded kicks, time gaps, the
rotating observer, moving boundaries and analytic pressure and magnetic tractions.

Independent checks integrate the cubic density against shell area, splitting at
half the support. Four quadrature points per piece integrate this degree-five
polynomial exactly in real arithmetic. In 24 random realizations per kernel
(seeds 0–23), the largest torque norm ratio of the error or normalized
reciprocity defect was 2.62 × 10⁻¹⁵ for direct sums and fully opened trees.
For free streaming with time-dependent mass, a moving origin, changing
velocity and rotating axes, both the fixed and changing selections closed
within 2.3 × 10⁻¹⁶ on the normalized scale over 512 irregular intervals
(32 seeds per selection, eight intervals each).

The independent near-corner example places sources of masses 0.01 and 1 at
(0, 0, 0) and (1, 1, 1). At (0.01, 0, 0) a centre-of-mass test alone accepted
the root at θ = 0.7. Its monopole gave a positive x acceleration in place
of −99.808 with G = 1. Force and potential now agree with direct sums just
inside and outside the corner when each source occupies a separate leaf.
Recompute wide-angle estimates that may be affected by this opening rule.

### Softening in compact and mixed sources

Place two equal unit masses at (0, 0, ±10⁻⁷). Give the target at (0, 2.81, 0)
a Plummer length of one, with no source softening and G = 1. For θ = 0.7,
0.5 and 0.001 the previous tree gave −0.253290 along y instead of −0.211805.
The new result agrees to within 3 × 10⁻¹⁶ in relative error at order 3.
For the compact spline test the closest particle is 0.85 from the target,
inside the 1.4 support even though the centre of mass is at distance 1.45.
Both the force and potential now resolve that particle.

For a nearly pointlike node of 127 sources with lengths 0.01 to 1, test
1,024 directions and distances 2.81 to 200 (seed 713). Use orders 0–5 and
variable target lengths. At θ = 0.5 the largest relative force difference
was 0.291% compared with the 0.294% bound for the length approximation.
At θ = 0.25 it was 0.0179%. This test isolates the length approximation by
keeping the source positions within 10⁻⁹ of the origin.

For a timing comparison, draw 65,536 sources and 1,024 targets from a unit
Gaussian (seed 8475). Draw masses uniformly from 0.2 to 2 and Plummer lengths
from 0.00375 to 0.0225. Use target length 0.01125 and two threads. An example
run took 0.13 s to build the tree. Median query times over three repeats were
0.086 s at θ = 0.5 and 0.58 s at θ = 0.25, compared to 0.55 s for a direct
sum. The respective acceleration norm ratios of the errors were 0.000368
and 0.0000202. These local timings illustrate a trade-off and can vary with
system load. Recompute previously softened tree results from the inputs.

### Force calibration

We also used three local outputs. Select spheres around the first central
subhalo, with radius min(100 kpc, R200c). Convert lengths and masses to physical
values, include formed stars, gas, dark matter, any black holes, coarse particles
and wind particles separately, and omit tracers. Unitless scale factor a and
reduced Hubble constant h enter the conversions. For each particle type freeze
the spline support at 2.8 min(a ε_comoving, ε_max,physical) / h in kpc. Convert
to physical velocities by adding the local expansion H(a) x to peculiar velocities.
Use the mass-weighted stellar peculiar velocity within 10 kpc plus H(a) C for
the observer at C. Project along the inner stellar angular momentum.

| Cutout | Halo | Output | Scale factor | Radius (kpc) | Source rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 2429 | 198 | 1 | 76.6753 | 115,496 |
| B0 | 274 | 98 | 0.99056814 | 100 | 2,152,657 |
| B1 | 274 | 99 | 1 | 100 | 2,144,873 |

In A and B1 each draw uses 512 formed stars within 10 kpc without replacement
(seed 0). Keep the targets fixed. Sum the source vectors at each target before
taking the ratio of the Euclidean norm of all torque differences to the norm of
all reference torques. The reference uses direct sums with the stated cut and
softening. Tree runs use leaf capacity 8, order 3 and six threads.

| Change from reference | A | B1 |
| --- | ---: | ---: |
| Tree θ = 0.70 | 0.006872 | 0.003754 |
| Tree θ = 0.50 | 0.002090 | 0.000955 |
| Tree θ = 0.25 | 0.0001124 | 0.0000745 |
| Direct, source radius 20 kpc | 0.009081 | 0.013108 |
| Direct, source radius 50 kpc | 0.002277 | 0.001911 |
| Direct, half the support | 0.174074 | 0.609102 |
| Direct, twice the support | 0.187782 | 0.542108 |
| Direct, shift origin by +0.1 kpc on x | 0.292834 | 0.387123 |

Only the first three rows estimate solver error. The others change the physical
measurement. At θ = 0.50 the 95th percentiles of individual relative errors were
0.00930 and 0.00751. Maxima reached 0.08389 and 0.07734. These are sample
diagnostics, without a general error bound.

For all five components of A, the maximum relative reciprocal torque defect over
nonzero scales was 1.50 × 10⁻¹⁴ for direct sums and 5.69 × 10⁻⁴ for the tree at
θ = 0.50. The corresponding norms of the net torque divided by the unsigned
scale were 1.84 × 10⁻¹⁶ and 7.21 × 10⁻⁵. Neither direction was inferred from the
other. As a separate model check, fit the fine dark matter of A about C at a
10 kpc scale with radial order 8. On all 3,482 inner stars, the torque difference
relative to the discrete halo was 1.000, 0.256, 0.209, 0.184 and 0.171 at
angular orders 0, 2, 4, 8 and 12. A spherical field gives zero torque about
its centre. Truncation and smoothing both matter here.

### Finite time interval

For B0 → B1 use a flat expansion history with Ωm = 0.3089, ΩΛ = 0.6911 and
H₀ = 67.74 km/s/Mpc. The interval is 136.4883 Myr. Use θ = 0.35 and a
128-target direct check at each measurement. Compare three-dimensional vectors
in common axes. Recompute each term independently with an integer intersection.

| Selection | Shared | Entered | Exited | Normalized residual |
| --- | ---: | ---: | ---: | ---: |
| Fixed inner B0 stars, draw 4,096 within 10 kpc, seed 42 | 4,096 | 0 | 0 | 0.585320 |
| All stars in a 2 kpc sphere at each output | 243,307 | 12,531 | 12,410 | 0.461429 |

For the second row, 255,717 and 255,838 stars contributed to the endpoint
stocks. Check the count, mass and torque sums in 160 × 160 pixels and 40 equal
cylindrical bins at each epoch. Use observed membership for this comparison.
There is no independent surface flux here. Normalize by |ΔL| plus the sum of
the magnitudes of all applied terms. Truncated sources, approximate gas
softening, endpoint sampling and unavailable force histories limit the
interpretation. These measurements demonstrate non-closure and do not
identify its cause.

Repeat each of the four selections on 512 target rows sampled without
replacement (seed 314 per selection), using the same sources. All target IDs
and all components of the six source torques matched the corresponding
full-batch values exactly in this build. This checks independence from the
target selection. Only the separate direct comparison tests tree accuracy.

### Independent gas surface check

For B0 and B1, use a translating ellipsoid with fixed 10, 7 and 5 kpc
semiaxes along the simulation axes. Count gas by generating point inside the
ellipsoid (11,469 and 8,995). Use the same centre and stellar bulk velocity
as above, and set the boundary velocity equal to the bulk velocity. A
displacement mismatch remains measurable. Use the nearest gas generating
point for each face centroid. Add expansion at the face. Estimate effective
pressure as (2/3) ρ u from specific internal energy u. Assume the recorded
magnetic field converts to gauss by h/a² times the square root of the code
pressure unit. This convention depends on the input files.

Refine a unit octahedron, normalize edge midpoints to the sphere and scale
to the ellipsoid. Compare against a separate contraction of the full stress
tensor. Move the mesh and centre together to test translation. The finest
524,288 faces sampled only 2,178 and 2,230 distinct gas cells. The 95th
percentile of distance to the assigned cell was 0.986 and 1.078 kpc.
Changing from 131,072 to 524,288 faces changed the integrated boundary,
pressure and magnetic vectors by 5.91%, 0.317% and 0.043% of the respective
finer vector norms. For six tessellations of the same ellipsoid the finest
relative vector scatters were 1.47%, 0.127% and 0.030%. The scatter is the
norm of the component sample standard deviations divided by the norm of
the mean vector, using the same tessellation at both endpoints.

The finest original orientation gave a normalized residual of 0.262508.
This is a check of measured surface terms and signs. It does not recover
the actual moving cell faces, mass sources, partial-cell stocks, unresolved
velocity correlations or substep impulses. Area coverage alone cannot
establish accuracy. The discretization comparisons are not error bounds.
