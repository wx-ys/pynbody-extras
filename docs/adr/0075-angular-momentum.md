# ADR-075 · Torque exchange and angular momentum accounting

[简体中文](0075-angular-momentum.zh-CN.md) · [FEAT-0085](../work/FEAT-0085/en.md)

Proposed for human review. Extend the existing [gravity solver](../../pynbodyext/gravity/README.md)
and detached measurements of [ADR-073](0073-snapshot-orbits.md).

## Physical question

[Lynden-Bell & Kalnajs (1972)](https://doi.org/10.1093/mnras/157.1.1) relate
wave torques to resonant exchange. [Athanassoula et al. (2013)](https://doi.org/10.1093/mnras/sts452)
compare evolving discs, gas and haloes. [Petersen et al. (2019), §4.2](https://academic.oup.com/mnras/article/490/3/3616/5586585)
isolate force contributions by orbital population. Keep selection independent of
the field estimator. An aperture need not identify trapped stars.
[Hopkins & Quataert (2011)](https://arxiv.org/abs/1007.2647) model inflow with
additional assumptions about shocks. Do not convert a torque to an inflow rate
without a dynamical model.

The tracer weighting in [García-Burillo et al. (2005)](https://arxiv.org/abs/astro-ph/0507070)
and [Ruiz-García et al. (2024)](https://doi.org/10.1051/0004-6361/202450935)
motivates reporting both a signed sum and a mass-weighted mean specific torque.
Sum the numerator and the mass over the same particles before dividing. An
unweighted mean of populated pixels would depend on resolution. Keep the full
three-dimensional lever even when displaying a projection.

## Forces and exchange

1. Evaluate each source once on the union of requested targets. Reduce one
   source at a time for matrices. Keep target rows and source columns. A
   source particle can also be a target. Match rows in the active selection,
   exclude that specific interaction and open its tree path. Reject repeated
   particle rows. Reject ambiguous intra-catalogue overlap by default.
2. Extend the native point-acceleration path to carry optional source row
   indices and target softenings. Use the same max(h_i, h_j) as self gravity,
   with the full support radius for the cubic spline. A supplied snapshot
   length is frozen. The adaptive corrections discussed by
   [Price & Monaghan (2007)](https://arxiv.org/abs/astro-ph/0610872) and
   [Hopkins et al. (2023)](https://arxiv.org/abs/2212.06851) require more
   information. Preserve the test-particle defaults and the meaning of θ.
   A light particle near a corner can sit next to a target even though
   the node's centre of mass is distant. Following the matched row cannot
   protect a different target group here. Apply the geometric safeguard of
   [Springel (2005), eq. 19](https://arxiv.org/pdf/astro-ph/0505010) to the
   existing walks for both acceleration and potential. Always open a node
   when all target coordinates are within 0.6 node widths of its geometric
   centre. This also covers targets just outside the faces. Wide-angle
   estimates can change. The force law, row exclusion and direct sums do not.
3. Use isolated forces by default. With a box, wrap levers about one origin.
   Direct sums can use nearest images for the pair displacement. Only use the
   isolated tree when all selected separations fit this common chart. A change
   of pair image can break the central-force proof with those levers. Neither
   operation includes gravity from an infinite periodic lattice.
4. For a common origin, the reciprocal sum of a central pair reduces to
   (r_i − r_j) × F_ij = 0. Check the raw diagonal and reciprocal defect,
   retaining a scale from unsigned particle torques even when the net is small.
   [Barnes & Hut (1986)](https://doi.org/10.1038/324446a0) provide the fast
   approximation. A one-sided traversal lacks a mutual interaction constraint.
   See [Dehnen (2000)](https://arxiv.org/abs/astro-ph/0003209) and
   [Marcello (2017)](https://arxiv.org/abs/1706.06989) for distinct force
   and torque conservation strategies. Do not impose antisymmetry by construction.
   Fitted fields describe continuum sources with unknown membership. They cannot
   exclude an individual contributor. Check errors against a matched particle
   reference separately.

### Softening in an accepted node

The far field of a Plummer particle always depends on h. Even at d = 2.81 h
the Newtonian acceleration is too large by (1 + h²/d²)³ᐟ² − 1 ≈ 19.59%.
Decreasing θ alone need not resolve a very compact source. Keep the existing
2.8 h near-field cut and use softened derivatives beyond it. For the compact
spline, only accept a Newtonian node if its entire cube clears the largest
pair support. Use the lower distance bound D from the target to that cube.

[Saitoh & Makino (2012)](https://arxiv.org/abs/1005.1752) analyse an additive
squared-length law and a separate opening test for the softening spread.
Our maximum rule needs a different approximation. Following the use of
node extrema in [Springel et al. (2021)](https://doi.org/10.1093/mnras/stab1855),
store both extrema. Raise each to at least the target length. Denote the
resulting squared lengths by a ≤ b. Use s = (a + b)/2 for the Plummer
derivatives. A common pair length is then exact. Otherwise open unless

    (b − a)/2 ≤ η (D² + s),     η = min(θ, 0.5)⁴ / 32.

For each original pair at separation r ≥ D, replacing its squared length
by s changes the scalar force factor by a ratio
[(r² + h²)/(r² + s)]³ᐟ² between (1 − η)³ᐟ² and (1 + η)³ᐟ². The potential
uses exponent 1/2. The chosen tolerance keeps this part of the pair force
error below 0.294% and tightens it by a factor of 16 in η per halving of θ
below 0.5. This bounds only the substitution before spatial expansion.
Multipole truncation, cancellations and net torque require direct checks.
Recompute affected softened tree measurements from the original inputs.

## Time and transport

Use a detached analysis over measured values or a Study timeline. Preserve
exact IDs, explicit missing outputs and provenance. An ID need not trace a gas
parcel across mass exchange or refinement. Use the finite product rule
Δ(m j) = mean(m) Δj + Δm mean(j) for persistent rows. Report entries and exits
separately. An independent outward flux enters the volume budget with a minus
sign and replaces the discrete exchange estimate. Pressure and magnetic stress
are tractions on the volume. Include either recorded impulses or integrated
rates for each channel, never both. Preserve unassigned discrepancies.

For the separation of gravitational, hydrodynamic and magnetic contributions,
see [Arroyo-Chávez et al. (2026)](https://arxiv.org/abs/2601.11830). Here a
symmetric stress tensor permits the volume integral of its torque density to be
written as a surface integral of lever crossed with traction. This requires
oriented boundaries and physical face fields. A cell-centre sample is an
estimate and may differ from the impulses applied in an integration step.

Use physical coordinates in one inertial basis for the inputs. Resolve a
translating origin and a change of basis explicitly. Keep finite endpoint
changes of representation separate from torque quadrature. The surface speed
enters the normal crossing rate. It does not define the carried angular momentum.

Express every integrated vector in the final basis of its interval. For a
translating stock L and basis rows Q, use Δ(Q L) = Q₁ ΔL + ΔQ L₀. Averaging
the two bases would suppress the very error we want to measure and can erase
an impulse under a half turn. Keep the additional endpoint correction from
co-rotating velocities explicit. This is a finite change of coordinates, with
no assumption about the rotation path between the two observations.
An externally accumulated boundary impulse uses the sign of the change
inside the volume and selects the full control-volume convention even when
snapshot surface rates are unavailable.

[Trapp et al. (2024), §2.2](https://doi.org/10.1093/mnras/stae2021) distinguish
instantaneous accelerations from contributions accumulated on individual kicks.
For an event log, sum the actual pre-kick mass times the cross product of the
contemporaneous lever with the velocity increment in a common inertial basis.
Match IDs or use the volume membership **at the event**. An absent event log
cannot establish that a channel vanishes.
[Cadiou et al. (2022)](https://arxiv.org/abs/2110.05384) illustrate why
spatial cancellation matters. [Kang (2026), preprint](https://arxiv.org/abs/2609.18343)
compares quadrature with endpoint changes. Test cadence, softening, membership
and force accuracy independently. Missing feedback, stress and external forces
cannot be inferred uniquely from non-closure.
