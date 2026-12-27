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
- [x] Recheck the existing point and self solvers against direct sums, including
  eccentric cells outside the geometric guard, changed masses, derivative orders
  and broad distributions of softening lengths. Measure cost on matched inputs.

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
With masses 0.05 and 1, a target at (0.11, −0.11, 0) lies just beyond the
enlarged cube. A width test there still predicts +0.219 along x at order 3.
Requiring the source radius about the mass centre to pass the same test
recovers −1.292. Rebuild this bound after changing the masses.

At a common offset of 2³⁸, use sources one unit apart with masses 1 and 2,
and a query 4,096 units from the first. Rounding the mass centre and then
discarding the dipole biased the potential by about 5 × 10⁻⁹. Retaining
the residual dipole restores agreement within 2 × 10⁻¹² at orders 2–5.
In an independent check of derivative signs, expand each pair's scalar
denominator as a power series about the node mass centre. Use 45 trials
per order from 0 to 5 (seed 714), 125 sources and 97 targets per trial.
For common lengths 0, 0.5 and 1.3 the largest absolute component difference
divided by the peak absolute reference component was below 2 × 10⁻¹⁵.

Promoting before unit conversion preserves a 1 pc separation near 10 Mpc
when the target is stored in single precision in pc and the source in kpc.
The previous conversion gave 1.953125 pc. Recompute affected measurements
from the original coordinates. For impulse logs use the event clock to
compare the right-inclusive interval edges. Tests include an update exactly
on the edge and another at the next representable value.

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
was 0.1544% against a 0.196% bound for the length approximation. At θ = 0.25
it was 0.00889%. Source positions within 10⁻⁹ of the origin isolate that term.
Two equal masses at z = ±0.4 with lengths 0.2 and 1 produce a transverse
acceleration of −1.7924 × 10⁻⁷ at (0, 20, 0). A common length alone gives
zero. Including the position-dependent length correction recovers this
component to 0.11% at order 3. The general bound in [ADR-075](../../adr/0075-angular-momentum.md)
only covers length approximation before spatial truncation.

For a larger force check, draw 65,536 sources and 1,024 targets from a unit
Gaussian (seed 8475). Draw masses uniformly from 0.2 to 2 and Plummer lengths
from 0.00375 to 0.0225. Use target length 0.01125 and two threads. The
acceleration error norm relative to direct summation was 0.000358 at θ = 0.5
and 0.0000200 at θ = 0.25. The same ratios for specific torque about
(0.01, −0.03, 0.02) were 0.00447 and 0.000270.

### Cost of the shared gravity changes

Compare the previous main revision cbdf58f, the original submission 170b382
and the reviewed solver with identical native build flags. Keep leaf capacity
8 and order 3. For 16,384 standard Gaussian sources and 1,024 external
points, draw both position arrays before drawing masses and lengths as
above, using seed 8475. With Plummer lengths uniform from 0.01 to 0.15,
the ratios of acceleration error norm to direct norm were

| θ | Previous main | Submitted | Reviewed |
| --- | ---: | ---: | ---: |
| 0.70 | 0.01008 | 0.000175 | 0.000260 |
| 0.50 | 0.00795 | 0.0000993 | 0.000157 |
| 0.25 | 0.00258 | 7.59 × 10⁻¹⁰ | 0.00000383 |

The submitted tree opened many more cells for this distribution. The
reviewed algorithm visits fewer nodes at the cost of some accuracy at
the same angle. At θ = 0.7 the potential error
ratios were 0.00251, 0.0000310 and 0.0000141. The native gravity sources
in cbdf58f and the updated main b2a92df are identical.

Check specific torque about the origin using the same targets and the
stacked vector norm. At θ = 0.5 the relative errors were 1.373%, 0.0632%
and 0.212%. At θ = 0.35 the reviewed tree reached 0.0452% at a median
cost of 291.6 million thread cycles, compared with 468.9 million
for the submission at θ = 0.5. These measurements use the same inputs
and one logical processor. Warm up each block, interleave the versions
and angles and take the median of 27 trials. Time only the query.

For this wide distribution the median build costs for 16,384 sources
were 46.2, 45.9 and 46.9 million thread cycles. Each build includes
copying the inputs. Release the tree outside the timer. Use 33 trials.

Repeat the query timing with 8,192 sources and 512 points drawn by the
same procedure. Entries are millions of thread cycles for one acceleration
query at θ = 0.7, excluding tree construction.

| Law | Previous main | Submitted | Reviewed |
| --- | ---: | ---: | ---: |
| Newtonian | 13.3 | 14.4 | 14.5 |
| Cubic spline, supports 0.00375 to 0.07 | 16.2 | 17.4 | 17.2 |
| Plummer, fixed 0.02 | 18.2 | 22.3 | 18.7 |
| Plummer, 0.01 to 0.15 | 16.6 | 92.0 | 43.5 |

For the last row, direct summation on the reviewed build used
40.1 million cycles. Mixed lengths can make the tree more expensive
than direct summation. For a separate particle query at θ = 0.5 replace
each even target i, starting at zero, with source 13i. Use target
lengths spaced uniformly from zero to 1.5 times the maximum source length.
The submitted and reviewed trees took 62.5 and 46.1 million cycles
(medians over 21 trials). Their acceleration error ratios were 0.000382
and 0.000334.

For 2,048 Newtonian particles a serial direct self query changed from
40.8 to 31.6 million cycles. For the 512 external points, unsoftened direct
accelerations with packed single-precision sources changed from 40.2
to 40.5 million cycles. The extra checks for tracers and singular pairs
remain active. Hardware, input layout and system load affect the timing.

For a thread comparison, draw 1,537 points and 8,192 sources with the
wide Plummer distribution. Leave processor affinity unchanged. These
are median milliseconds per acceleration query over 21 trials per
setting. Interleave versions and thread counts after warmup. Exclude
construction. Every version gave identical arrays across thread counts
in this build.

| Query | Previous main | Submitted | Reviewed |
| --- | ---: | ---: | ---: |
| Direct, 1 thread | 143.5 | 134.5 | 84.6 |
| Direct, 6 threads | 34.4 | 35.7 | 25.2 |
| Tree, θ = 0.5, 1 thread | 54.6 | 179.4 | 80.2 |
| Tree, θ = 0.5, 6 threads | 14.4 | 48.4 | 20.3 |

The middle half of tree timings with six threads spanned 13.3–15.9,
45.4–55.0 and 19.0–24.5 ms respectively. For unsoftened direct queries
with packed single-precision sources, the single-thread medians were
77.6, 78.3 and 89.1 ms. Their quartiles overlap. At six threads the same
medians were 23.8, 22.8 and 22.5 ms. Avoid extrapolating a speedup from
one softening law or input layout to another.

Budget one extra double per node for the opening test, one for the
minimum length if softened, and four more per node for a Plummer tree
with varying lengths. The serial pair loop keeps one accumulator per
particle. Recompute affected tree results from original inputs.

### When the physical torque is small

Start a fresh generator at seed 8475. Draw 4,096 three-dimensional standard
Gaussian positions, then uniform masses in [0.2, 2] and Plummer lengths in
[0.01, 0.15]. Give every (x, y, z) a partner at (x, −y, −z) with the same
mass and length. Use 64 external points equally spaced from 0.25 to 3 on
the x axis. For each pair only the axial force survives, so the exact
specific torque about the origin is zero. Multiply the two masses by
1 + δ and 1 − δ. The axial force is unchanged and the transverse force
is 2δ times the original first member's transverse force.

Use δ = 0.001, leaf capacity 8 and order 3. Rotate the entire problem
twelve times. For each rotation take the orthogonal factor of a fresh
3 × 3 standard Gaussian matrix with positive triangular diagonal, then
flip the last column if needed for a proper rotation. Compare stacked
vectors against the analytic pair sum. The specific torque norm is only
0.00013835 times the norm of |**r**| **a**. The median relative errors
over these orientations were

| θ | Acceleration | Specific torque |
| --- | ---: | ---: |
| 0.50 | 0.000201 | 0.849 |
| 0.35 | 0.0000347 | 0.233 |
| 0.25 | 0.00000579 | 0.0396 |
| 0.15 | 0.000000175 | 0.00109 |

At θ = 0.5 the median specific torque error ratio was 3.46 on the previous
main and 0.384 in the submission. With δ = 0 the relative torque error
is undefined. Use the norm of |**r**| **a** as the scale. At θ = 0.5
the reviewed tree gives a median of 0.000117 on that scale. Direct sums
and fully opened trees stayed below 4 × 10⁻¹⁵ on that scale for both δ
values. Use a direct control sample and vary θ for the measured torque.
These figures depend on the geometry and signal strength.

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
| Tree θ = 0.70 | 0.006798 | 0.002767 |
| Tree θ = 0.50 | 0.002094 | 0.000713 |
| Tree θ = 0.25 | 0.0001122 | 0.0000651 |
| Direct, source radius 20 kpc | 0.009081 | 0.013108 |
| Direct, source radius 50 kpc | 0.002277 | 0.001911 |
| Direct, half the support | 0.174074 | 0.609102 |
| Direct, twice the support | 0.187782 | 0.542108 |
| Direct, shift origin by +0.1 kpc on x | 0.292834 | 0.387123 |

Only the first three rows estimate solver error. The others change the physical
measurement. At θ = 0.50 the 95th percentiles of individual relative errors were
0.00929 and 0.00574. Maxima reached 0.08323 and 0.05505. These are sample
diagnostics, without a general error bound.

For all five components of A, the maximum relative reciprocal torque defect over
nonzero scales was 1.50 × 10⁻¹⁴ for direct sums and 5.69 × 10⁻⁴ for the tree at
θ = 0.50. The corresponding norms of the net torque divided by the unsigned
scale were 1.84 × 10⁻¹⁶ and 6.18 × 10⁻⁵. Neither direction was inferred from the
other. As a separate model check, fit the fine dark matter of A about C at a
10 kpc scale with radial order 8. On all 3,482 inner stars, the torque difference
relative to the discrete halo was 1.000, 0.256, 0.209, 0.184 and 0.171 at
angular orders 0, 2, 4, 8 and 12. A spherical field gives zero torque about
its centre. Truncation and smoothing both matter here.

### Existing circular speed and binding measurements

Centre A on C. Let **z** be the inner stellar spin direction and **x** the
normalised cross product of the original +z axis and **z**. Use **z** × **x**
for **y**. Assign the same 300 pc Plummer length to all particles to
isolate the change of solver on a fixed mass distribution. This is a
controlled test, separate from the snapshot softening prescription above.

Use all 115,496 particles for 32 equal radial bins from 0.5 to 10 kpc.
At each bin centre sum the softened forces independently. Preserve the
existing definitions. The four cardinal directions of the midplane rotation
curve use the mean inward radial force. The eight azimuths of `vcirc` use the
mean acceleration magnitude. The two direct estimates differ by 0.623% of
the norm of the former. The midplane query agrees with its independent
reference to 4 × 10⁻¹⁵ in relative norm.

For binding, isolate the 3,482 stars within 10 kpc. Sum the potential
energy once per unordered pair, excluding the diagonal. The direct
`SelfBinding` result agrees to 9 × 10⁻¹⁶. This calculator retains its
own restriction 0 ≤ θ ≤ 1/√3. Compare each tree prediction to the direct
reference for its own observable. Relative errors on A were

| Observable | Previous main | Submitted | Reviewed |
| --- | ---: | ---: | ---: |
| `vcirc` speed, θ = 0.70 | 0.01130 | 0.000846 | 0.000428 |
| Stellar self-potential energy, θ = 0.50 | 0.00767 | 0.00001127 | 0.00001112 |

### Finite time interval

For B0 → B1 use a flat expansion history with Ωm = 0.3089, ΩΛ = 0.6911 and
H₀ = 67.74 km/s/Mpc. The interval is 136.4883 Myr. Use θ = 0.35 and a
128-target direct check at each measurement. Compare three-dimensional vectors
in common axes. Recompute each term independently with an integer intersection.

| Selection | Shared | Entered | Exited | Normalized residual |
| --- | ---: | ---: | ---: | ---: |
| Fixed inner B0 stars, draw 4,096 within 10 kpc, seed 42 | 4,096 | 0 | 0 | 0.585403 |
| All stars in a 2 kpc sphere at each output | 243,307 | 12,531 | 12,410 | 0.461611 |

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

Finally evaluate the union of the two selections once per output. At
B0 the selections shared 2,025 stars, giving 257,788 unique targets.
At B1 they shared 2,002, giving 257,932 targets. Match by integer ID
and compare every target's mass, row, position, velocity and all six
source torque vectors with both separate measurements. The maximum
absolute torque difference was zero in this build.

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

The finest original orientation gave a normalized residual of 0.262511.
This is a check of measured surface terms and signs. It does not recover
the actual moving cell faces, mass sources, partial-cell stocks, unresolved
velocity correlations or substep impulses. Area coverage alone cannot
establish accuracy. The discretization comparisons are not error bounds.

## Outcome

The two particle calculators, profile and map reductions, surface measurement
and timeline budget are available through the existing analysis interfaces.
The shared gravity solver now checks source identity, softened far fields
and off-centre nodes. Recompute affected tree measurements, unit conversions
and event assignments from the original inputs. Accuracy remains sensitive
to particle selection, opening angle and output cadence. See the paired
[guide](../../torque.md) and the validation above before interpreting a
net torque or residual.
