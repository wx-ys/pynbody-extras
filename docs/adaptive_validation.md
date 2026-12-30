# Adaptive potential validation and cost

[简体中文](adaptive_validation.zh-CN.md) · [User guide](adaptive_potential.md) · [Method choices](adr/0089-adaptive-expansion.md)

The tests ask three separate questions. Can the representation reproduce
a chosen force law? Does it recover a known smooth field from noisy
particles? How far can an orbit drift in the wrong field even with an
accurate integrator? All published numbers below use synthetic sources.

## Reproduce the experiments

Run from the repository root with the managed environment and native kernels.
Use one BLAS thread for the accuracy run. The timing driver starts a new
worker per source count and sets its own thread limits.

```sh
uv run --no-sync python -m benchmarks.compare.adaptive_accuracy --output .cache/accuracy.json
uv run --no-sync python -m benchmarks.compare.adaptive_dynamics --output .cache/dynamics.json
uv run --no-sync python -m benchmarks.compare.adaptive_scaling --threads 1 --repeat 5 --output .cache/scaling.json
uv run --no-sync python -m benchmarks.compare.adaptive_angular --repeat 5 --output .cache/angular.json
```

The [accuracy driver](../benchmarks/compare/adaptive_accuracy.py) saves the
individual realizations, including failures. The [analytic fields](../benchmarks/compare/potential_controls.py)
use the same physical value of G and independent potentials, gradients and
densities. Here a force error is the norm of the vector difference divided by
the local reference magnitude above the zero threshold. Component errors
use the component rms over the region. See the [guide](adaptive_potential.md)
for zero, phase and unit conventions. Reported P95 values use linear
interpolation. For random samples the tables give the median of six **P95s**.
A pooled number is descriptive. Acceptance requires every declared region.

## Spheres, sampling and softening

Sample radii by inverse enclosed mass and orientations isotropically. Normalize
independent uniform weights in [0.5, 1.5] to a fixed total, with seeds 91–96.
Use a Hernquist cusp (0.43 kpc, 3 × 10¹⁰ Msol) and a Plummer core
(2.1 kpc, 6 × 10⁹ Msol). Select on eleven rings in four groups and test
on rings with displaced azimuths and radii, two axial points and a point at
60 scale lengths. Include a ring near 0.0175 scale lengths where even
small absolute fluctuations matter.

The fixed SCF uses the correct basis and scale with (8,4) and no symmetry.
The adaptive SCF estimates scales from the sample and selects against the
analytic field. All 24 realizations chose the matching radial basis. In
23 cases only the leading term was retained. The 10⁴-source Hernquist
draw with seed 91 chose (8,0) and still missed a regional budget. Counts include
both selection and validation under the default tolerances. Direct columns
use the same particles with Plummer lengths ε in units of the analytic scale.
All four errors in the table are dimensionless fractions **against the smooth field**.

| Density | N | Adaptive | Fixed | Direct ε=0.03 | Direct ε=0.2 | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hernquist | 10⁴ | 0.0296 | 0.416 | 0.736 | 0.961 | 5/6 |
| Hernquist | 10⁵ | 0.00807 | 0.187 | 0.699 | 0.961 | 6/6 |
| Plummer | 10⁴ | 0.0242 | 3.08 | 3.43 | 1.08 | 5/6 |
| Plummer | 10⁵ | 0.00626 | 1.20 | 1.46 | 0.507 | 6/6 |

Near the core, local force ratios can exceed one. Smoothing the cusp changes
the force even at infinite N. Reversing the reference also changes the
denominator. At 10⁵ the selected Hernquist field versus the **softened
particles** has median P95 of 2.25 and 24.3 at those two lengths. In the
same runs, direct versus the independently blocked kernel sum on the first
eight validation points had P95 below 2 × 10⁻¹⁴ across all draws and settings.
The large discrepancies with smooth truth include sampling and softening bias.
They cannot be assigned to the solver or to angular truncation alone.

## Testing radial orders against a different density profile

Use the [Dehnen family](https://doi.org/10.1093/mnras/265.1.250) with scale
1 kpc, M = 10¹⁰ Msol and M(<r) = M u^(3−γ), where u = r/(1+r) with
r in kpc. The density slopes are −γ at the centre and −4 at large radius.
Use 96 Gauss–Legendre nodes in u with weights proportional to u^(2−γ),
10 polar nodes and 24 azimuths. Compare limits of one and nine real
coefficients. Select on 60 log-spaced radii from 0.08 to 25 kpc. For
validation, increase each radius by 1.7% and change directions. Test a
further 24 points between 0.001 and 0.04 kpc separately.

| γ | Force, cap 1 | Force, cap 9 | Density, cap 9 | Inner force, cap 9 | Inner force, nmax=64 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.519 | 0.0407 | 0.0213 | 9.11 | < 10⁻⁸ |
| 0.5 | 0.438 | 0.0366 | 0.0355 | 4.65 | 0.00468 |
| 0.8 | 0.311 | 0.0109 | 0.0313 | 1.03 | 0.00371 |
| 1.2 | 0.218 | 0.00972 | 0.0645 | 0.506 | 0.00781 |
| 1.5 | 0.344 | 0.0336 | 0.205 | 0.819 | 0.0321 |

All entries are P95 fractions. Density uses the rms of the reference
density in the validation sample. With a nine-term cap all five fits chose
Hernquist (4,0) and passed the 5% force budget on the stated interval.
None met it on the inner probes. The density error reaches 20.5% even in
the validation sample. A force budget alone is insufficient for density work.

The final column is a separate 65-term radial control with the same
Hernquist scale. Integrate shell masses with 192 Gauss–Jacobi nodes,
absorbing the u^(2−γ) weight in the rule. Repeating with 96 nodes changes
each inner P95 by less than 10⁻⁸. At γ = 1.5 ordinary Gauss–Legendre
gives 0.0417 with 96 nodes and 0.0322 with 384. High radial orders can
resolve this interval given adequate source sampling. Such quadrature
does not model the shot noise of a particle simulation.

## Recovering a weak torque

Let t = 1 / √(1 + r²) in units of 1 kpc, H₁ = x cos α + y sin α and
H₂ = (x² − y²) cos 2β + 2xy sin 2β. Use α = −0.31 and β = 0.63 radians.
The reference potential is −GM (t + b₁ H₁ t³ + b₂ H₂ t⁵). Obtain positive
density weights from −∇²(Hₗ t^(2l+1)) = (2l+1)(2l+3) Hₗ t^(2l+5).
The odd term displaces the mass centre in this fixed frame.

- With b₁ = 0.008, b₂ = 0.014, use product quadrature with 24 radial nodes,
  10 polar nodes and 24 azimuths. One projection serves six alternatives.
  The axisymmetric candidate keeps vector P95 below 4% in the bar but
  loses 100% of **both** complex modes. A protected (0,2) expansion with
  free azimuths passes. Across the four validation regions, P95 phase errors
  stay below 2 × 10⁻¹² degrees and the normalized Poisson density error
  stays below 5 × 10⁻¹¹. This is a matched basis with deterministic quadrature.
- With independent draws use b₁ = 0.04, b₂ = 0.08 and seeds 170–175. Evaluate
  the same (8,6) expansion on three new rings of 32 angles. Compare raw
  coefficients, shrinkage λ = 3, and the same shrinkage protecting just
  the (n,l,m) pairs (0,1,1) and (0,2,2) in addition to the leading monopole.
  The table reports raw / filtered / protected in that order.

| Signal | N | Vector P95 | m=1 complex error | m=2 complex error | m=2 phase (deg) |
| --- | ---: | --- | --- | --- | --- |
| Sphere | 10⁴ | 0.161 / 0.0737 / 0.0792 | 0.0290 / 0.00794 / 0.0193 | 0.0303 / 0.00874 / 0.0223 | undefined |
| Sphere | 10⁵ | 0.0471 / 0.0184 / 0.0192 | 0.00609 / 0.00204 / 0.00599 | 0.00988 / 0.00294 / 0.00544 | undefined |
| Perturbed | 10⁴ | 0.166 / 0.0824 / 0.0810 | 0.360 / 0.351 / 0.255 | 0.278 / 0.197 / 0.222 | 6.58 / 4.54 / 4.52 |
| Perturbed | 10⁵ | 0.0452 / 0.0196 / 0.0191 | 0.131 / 0.110 / 0.0934 | 0.0824 / 0.0455 / 0.0473 | 1.90 / 0.918 / 0.914 |

On the sphere the harmonic denominator falls back to the force scale.
Protecting the two pairs helps the m=1 signal in these draws and retains
more noise in a sphere. No filter wins every test. Calibrate protection
with independent draws appropriate to the science case.

For 128 independent Plummer samples of 1,024 sources, compare the mean
estimated variance to the observed sample variance across realizations
for 18 real coefficients at (1,2). The median ratio is 1.020 with range
0.780–1.317 for fixed-mass influence covariance. For 96 Poisson draws
on each of the first 16 realizations it is 0.987 with range 0.756–1.285.
These are calibration checks of marginal variances. They do not test
inter-mode independence or correlations among simulation particles.

The [five-component control](../tests/test_adaptive_science.py) combines
five equal masses. Four are spherical. Only the third carries both modes,
at five times their final amplitudes. Each component can use a monopole
or all orders through l=2 with n=0. With 13 real coefficients the search
can refine just one component. Of 32 combinations, six are affordable.
A budget of six tests all six, finds the perturbed component and recovers
the held-out bar m=2 coefficient to relative error below 10⁻⁸.

## Compact bulge, thin disc and extended halo

Use disjoint samples for a Hernquist bulge (2.2 × 10⁹ Msol, 0.18 kpc),
a Kuzmin sheet (10¹⁰ Msol, a = 1.4 kpc) and a Plummer halo (5 × 10¹⁰ Msol,
6 kpc). Represent both spherical components by unsoftened monopoles.
Integrate the sheet mass with R = a tan u and dM/M = sin u du.
Plummer softening ε = 0.115 kpc replaces |z| by √(z² + ε²) in the
sheet potential. This gives an exact independent Miyamoto–Nagai field.
Use four azimuths and retain m=0 on nested 11², 21² and 41² knot grids.
The fits share 6,724 sampled values per realization, using 6,601 gravity
queries after folding the axis. Include a competing
axisymmetric (8,6) disc SCF. Its vertical force P95 on the selection
disc exceeds 40% at 24,576 disc sources.

| Disc sources | Direct sheet / analytic sheet | Selected sum / analytic sum | Vertical error of sum | All regions pass |
| ---: | ---: | ---: | ---: | --- |
| 3,072 | 0.0307 | 0.0206 | 0.0686 | no |
| 24,576 | 4.34 × 10⁻⁵ | 5.09 × 10⁻⁵ | 1.96 × 10⁻⁴ | yes |
| 92,160 | 6.60 × 10⁻⁹ | 4.64 × 10⁻⁵ | 1.58 × 10⁻⁴ | yes |

Each column uses P95 on the same held-out disc rings. All three choices use
the 41² grid. Require 1% vector and 3% vertical error in every group,
alongside the angular checks. The coarsest particle quadrature fails even
on this grid. As quadrature improves, interpolation sets a residual floor.
Grid evaluation outside R ≤ 6 kpc and |z| ≤ 4 kpc raises a domain error.
The grid has no measurable far-field monopole.

## A localized companion

The [angular experiment](../benchmarks/compare/adaptive_angular.py) puts
10¹¹ Msol at the origin and 7 × 10⁷ Msol at R = 8 kpc, azimuth 0.381 rad.
Both use the same Plummer length. Sample 23 × 9 knots with 0.0625 kpc
radial spacing around the companion and 384 azimuths. All four candidates
share 76,041 distinct gravity queries. Select on 513 angles at (R,z) = (8,0).
Check the analytic sum on 521 shifted angles at (8.033,0.02) kpc, between
the knots. Set P95 limits of 5% on vector force, 10% on tangential force and
1% on complex m=2. Check density separately.

| Max m | Vector, ε = 0.25 | Tangential, ε = 0.25 | Tangential, ε = 0.5 | Density, ε = 0.25 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.02614 | 0.7674 | 0.5444 | 0.668 |
| 64 | 0.01291 | 0.4068 | 0.1083 | 0.375 |
| 96 | 0.00541 | 0.1717 | 0.0169 | 0.221 |
| 128 | 0.00241 | 0.0709 | 0.00251 | 0.105 |

The cheaper passing orders were 128 and 96 for 0.25 and 0.5 kpc respectively.
Raising the angular sampling to 512 preserved both selections. Selected
coefficients matched standalone fits. For ε = 0.25 kpc, m=2 complex error
was about 0.00010 throughout. Its small error misses the localized force.
At order 32 the tangential RMS was 0.6631, almost exactly the discrete
minimum for this band. At order 128 it was 0.0578. Recovering a given
softened source does not establish a need to reproduce every density
fluctuation in a smooth galaxy.

Use the same [measurement protocol](#wall-time-accuracy-and-memory) for
this separate five-repeat run on a shared workstation. Set the OpenMP
and BLAS worker counts to one. Time 8,192 positions per call in a
precompiled field. The last column is the peak traced allocation during
a NumPy call, excluding the persistent spline.

| Max m | Coefficients MiB | Compiled cells MiB | Compile ms | Native ms | NumPy ms | NumPy peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.103 | 1.40 | 9.76 | 16.7 | 165 | 22.6 |
| 64 | 0.204 | 2.77 | 14.0 | 37.8 | 399 | 22.4 |
| 96 | 0.305 | 4.15 | 28.8 | 52.4 | 493 | 22.4 |
| 128 | 0.406 | 5.52 | 47.1 | 65.9 | 638 | 22.3 |

The largest absolute acceleration difference between native and NumPy
was below 1.3 × 10⁻¹¹ (km/s)²/kpc. A single unblocked gather of the
16 spline coefficients per real mode at order 128 would take 257 MiB.
The reference now limits each gather to 16 MiB. The native recurrence
needs only a wider input check for the 257 real amplitudes.

## Orbital fidelity

Start at x = 1, v = 0. For frequencies 1 and 1.01 the **force mismatch
is 2.01%** at a common nonzero position. The analytic phase difference
grows from 0.1π to 0.4π to π after 5, 20 and 50 true periods.
At time 100π the two exact solutions have opposite positions and
each conserves its own energy. This model error remains when reducing
the step. For leapfrog compare the line estimate to the discrete angular
frequency 2 asin(Ω Δt / 2) / Δt. For DOP853 use Ω and set relative and
absolute tolerances to 10⁻¹¹ and 10⁻¹³. Use kpc/(km/s) as the time unit,
converted to Myr for integration.

| Ω=1.01, 50 periods | Max relative energy error | Additional phase error (rad) | Integrator ΔΩ | Estimated Ω minus discrete target |
| --- | ---: | ---: | ---: | ---: |
| Leapfrog, 32 steps per period | 0.00983 | 0.520 | 0.00166 | < 10⁻¹⁴ |
| Leapfrog, 64 steps per period | 0.00246 | 0.130 | 0.000414 | < 10⁻¹⁴ |
| DOP853, 32 outputs per period | 9.43 × 10⁻¹² | −4.86 × 10⁻¹¹ | 0 by convention | −1.55 × 10⁻¹³ |

The frequency estimates here use a **single sinusoid**. For a finite,
multi-line track inspect the span of signed integer-relation residuals
over both half-windows, the full record and repeated runs. Retain
unresolved lines and sensitivity to duration, sampling and potential.
Neither energy conservation nor a stable frequency ratio proves trapping.

## Circular orbits, stellar labels and tides

In the [downstream comparison](../benchmarks/compare/adaptive_dynamics.py)
keep the same composite sources with 24,576 sheet nodes. Vary only the
disc representation. Use seven radii from 0.4 to 3.6 kpc in the midplane.
For each of 15 signed fractions per radius set |v| = v_c and put the
remaining speed in the radial direction. The energy is exactly E_c(R), so
the independent circularity is v_phi / v_c. Include both sides of ±0.7
at a distance of 0.001 from the cut. Use 512 curve radii and 16 azimuths
in the stellar measurement. Compare the signed tidal tensor to the exact
analytic second derivatives at those seven radii, using the Frobenius
norm of the residual divided by the true tensor norm.

| Disc | Absolute ε error P95 | Different labels / 105 | Tidal relative P95 | Tidal step change P95 |
| --- | ---: | ---: | ---: | ---: |
| SCF (8,6) | 0.00225 | 2 | 0.731 | 3.16 × 10⁻¹² |
| 11² grid | 3.10 × 10⁻⁶ | 0 | 0.105 | 0.000230 |
| Selected 41² grid | 1.71 × 10⁻⁸ | 0 | 0.0116 | 0.0000614 |

All 105 rows have a matched circle in every fit. These are labels from
the same threshold rule applied to exact and measured ε. There is no
physical membership truth in this constructed sample. Comparing 0.1 pc
and 0.2 pc differentiation steps gives the smallest change for the field
with the largest tidal bias. A force budget alone cannot certify tides.

Start seven prograde circular trajectories with the exact analytic v_c.
Integrate them in each field using leapfrog. At 768 Myr and Δt = 0.2 Myr
compare unwrapped azimuths to the exact circular solution and separately
to trajectories in the analytic field using the same integrator and cadence.
The paired column takes a maximum **after** subtracting per-orbit phases.
The frequency column uses relative errors of 14 leading x and y lines
against the exact angular speeds, requesting two terms and at least one cycle.

| Field | Max relative energy error | Max phase error (rad) | Paired phase (rad) | Frequency P95 |
| --- | ---: | ---: | ---: | ---: |
| Analytic | 1.38 × 10⁻⁷ | 0.0701 | 0 | 0.000312 |
| SCF disc | 9.42 × 10⁻⁶ | 15.23 | 15.24 | 0.109 |
| 11² grid | 1.33 × 10⁻⁷ | 0.154 | 0.154 | 0.00402 |
| Selected 41² grid | 1.38 × 10⁻⁷ | 0.0702 | 0.00322 | 0.000312 |

Halving Δt from 0.4 to 0.2 Myr reduces the analytic-field phase error
from 0.281 to 0.0701 rad. Both steps give 0.00322 rad of paired error
for the selected grid. At 256 Myr even the analytic-field frequency P95
is 0.0581 for the finer step. The short time series limits several outer
orbits. At 768 Myr all seven selected-field tracks support a stable 1:1
candidate under the full and half-window check. The failed field budgets
withhold family labels for the other fits. Inspect duration and step
convergence before inferring a frequency from any fitted field.

## Wall time, accuracy and memory

The [profiling driver](../benchmarks/compare/adaptive_scaling.py) uses a
Plummer realization (seed 301) and Cartesian queries (seed 92). These are
medians of five timings on a shared Windows machine (build 26300, Intel
Core i7-1360P, Python 3.11.15, NumPy 2.3.5, SciPy 1.16.3). Use one native
worker and one BLAS thread. Times include returned arrays. Small timings
use multiple calls. CPU contention and clock changes affect the results.
Timing is evidence for choosing a method, never an input to selection.

### Projection and field construction

Times in milliseconds. Compare independent legacy fits at (0,0), (4,2),
(8,4) with one (8,4) projection retaining influence statistics, followed
by all three truncations. Keep the Plummer scale at 1 kpc and allow all
harmonics. The complete three-candidate fit includes validation of inputs,
scoring on 256 positions, compilation and the selected field report.

| N | Three independent | One projection | Three truncations | Full search | Projection traced MiB | Process peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10⁴ | 56.7 | 34.4 | 0.889 | 43.4 | 5.15 | 112 |
| 10⁵ | 567 | 237 | 1.41 | 320 | 5.84 | 138 |
| 10⁶ | 6,540 | 3,212 | 1.33 | 3,790 | 15.5 | 541 |

At 10⁶ the shared projection plus truncations take about half the projection
time of three independent fits. The largest coefficient difference divided
by the array norm (Frobenius norm for both) is below 2.1 × 10⁻¹⁶.
On the same 256 extra positions the fixed high-order force P95 and the
chosen monopole P95 are 0.0728 / 0.00262, 0.01735 / 0.000460 and
0.005705 / 0.000237 in order of increasing N. This exact-scale example
favours the monopole. The process peak includes imported libraries,
inputs, solver, evaluation and integration. The projection number is
a separate tracemalloc peak and may omit native allocations.

For blocks of 8,192 particles, computing radial orders 0 to 32 together
at Gegenbauer parameter 5 took 3.11–4.38 ms. Evaluating each order
with the special function took 37.1–51.7 ms. Regular angular harmonics
through degree 4 took 4.63–6.24 ms. The recurrence speeds up projection
and the fixed implementation remains a numerical control.

The following grid timings in milliseconds use 9 × 9 × 8 gravity samples,
m ≤ 2, Plummer ε = 0.22 kpc, tree θ = 0.5 and order 3. The sampling
columns exclude tree construction. The spline column builds the NumPy
evaluator from modes. Reuse a tree for repeated samples at fixed sources.

| N | Source setup | Build tree | Direct | Tree | FFT | Spline |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10⁴ | 0.0358 | 21.1 | 53.0 | 45.3 | 0.0496 | 1.85 |
| 10⁵ | 1.86 | 339 | 612 | 319 | 0.0617 | 2.18 |
| 10⁶ | 52.2 | 3,564 | 8,319 | 2,142 | 0.0485 | 3.25 |

Check 256 independent positions against the native softened direct sum.

| N | Tree vector | Tree tangential | Grid vector | Grid tangential |
| ---: | ---: | ---: | ---: | ---: |
| 10⁴ | 0.000671 | 0.0287 | 0.0255 | 1.34 |
| 10⁵ | 0.000474 | 0.0481 | 0.00903 | 1.77 |
| 10⁶ | 0.000359 | 0.0846 | 0.00398 | 1.54 |

The finite sphere has weak, noisy tangential structure. A coarse grid fits
the vector much better than it fits that component. Even a tree with a small
vector error needs its own torque audit. Building it for one small grid may
take longer than direct summation.

### Repeated evaluation and integration

After fitting, field shape sets the dominant evaluation cost. The following
milliseconds are from the 10⁶-source worker. The checked call includes units
and public input validation on a previously compiled model. Internal batch
timings evaluate both potential and acceleration without unit conversion.

| Field | Compile | Single with compile | Checked single | Native 1 / 1,024 / 16,384 | NumPy 1 / 1,024 / 16,384 |
| --- | ---: | ---: | ---: | --- | --- |
| SCF (8,4) | 0.170 | 0.260 | 0.0696 | 0.00651 / 1.33 / 21.1 | 0.437 / 6.78 / 186 |
| Grid m ≤ 2 | 3.11 | 3.68 | 0.0793 | 0.00822 / 0.203 / 4.63 | 0.426 / 3.76 / 135 |

On the first 1,024 points the native and NumPy vector P95 differences
were below 7 × 10⁻¹⁶ for both representations and every N. The checked
16,384-point calls peaked near 1.01 MiB of traced allocations. Call
`compile()` once for repeated public use. The integrator prepares the
field once and batches the active trajectories.

| Field | 1 orbit (ms) | 64 orbits (ms) | 256 orbits (ms) | Max energy drift at 256 |
| --- | ---: | ---: | ---: | ---: |
| SCF (8,4) | 14.8 | 35.6 | 131 | 9.01 × 10⁻⁷ |
| Grid m ≤ 2 | 15.2 | 18.0 | 101 | 3.77 × 10⁻⁸ |

Each call includes 256 leapfrog steps of 0.05 Myr, output every fourth
step and invariant diagnostics. The measurements support keeping the
existing native evaluators. The large costs at these orders are source
projection, gravity sampling and tree construction. The timings exclude
bootstrap. A grid bootstrap rebuilds gravity for each changed mass draw.
For concurrent studies, cap BLAS and gravity workers per process.

## Applying the checks to simulations

A separate local feasibility run used two snapshots of one system and
one snapshot of a second. Centre and unwrap once in physical units, fix
the stellar angular momentum axis, keep all gravitating mass in the
aperture and distinguish winds from stellar tracers. Reserve independent
ring positions and stellar starts. Compare a coarse and refined grid to
direct summation, then vary the orbit step at fixed duration. Only the
restricted inner field in one system met the declared budgets. A broader
fit failed a tangential constraint even when vector errors were small.
A separate fixed-frame comparison partitioned both epochs into five
disjoint source selections. Matched coefficients could be compared,
but neither field met the trajectory budget. These checks establish
workflow feasibility only. The input data and numerical results stay local.

### Checking a frozen particle field

For an orbital check, sort the reserved starts by initial cylindrical
radius and sample the inner, middle and outer parts. Integrate the same
starts twice with a direct softened acceleration in an independent ODE
solver, tightening the tolerance. Keep every source fixed, including the
source at a tracer's original position. Integrate the fitted fields with
that solver at the tighter tolerance. Next halve the step of the fourth-order
symplectic integrator, keeping the output times fixed. Compare unwrapped
azimuths, positions and spectral lines against the direct tracks. A small
set of nearly circular starts does not test eccentric halo orbits.

For an independent circularity check in a Plummer field, use the direct
potential at the stars and integrate the mid-plane field over azimuth
analytically. For a source of mass M at cylindrical radius s and height z,
let h² = z² + ε², A = (R+s)² + h², B = (R−s)² + h² and μ = 4Rs/A.
Its contributions at radius R are

- ⟨Φ⟩ = −2GM K(μ)/(π√A)
- v_c² = R d⟨Φ⟩/dR = GM [K(μ) + (R² − s² − h²) E₂(μ)/B]/(π√A)

Here K and E₂ are complete elliptic integrals evaluated using the
[parameter μ](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.ellipk.html).
The [definitions](https://dlmf.nist.gov/19.2) and
[derivatives](https://dlmf.nist.gov/19.4) in terms of the modulus use √μ.
Check the summed expressions by increasing the number of direct azimuthal
samples. Verify that circular energy and angular momentum increase along
the matched branch. Compare Jz/Jc(E) using a second, finer table without
extrapolating. This tests the circularity convention under the chosen
softening. It gives no physical membership labels.

In the local check, radial refinement had the largest effect on the sampled
tidal tensors. Extra vertical knots mattered more for the largest circularity
residuals. Neither change resolved the tangential error from truncating the
angular series. Check these choices separately and reserve new validation
positions after changing a selection rule.
