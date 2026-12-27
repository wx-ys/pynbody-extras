# ADR-075 · Torque exchange and angular momentum accounting

[简体中文](0075-angular-momentum.zh-CN.md) · [FEAT-0085](../work/FEAT-0085/en.md)

Implemented in PR #171. Extend the existing [gravity solver](../../pynbodyext/gravity/README.md)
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
   The guard alone misses an offset pair just outside it. Retain the width
   test and additionally require the source radius about the expansion centre
   to be smaller than θ times the target distance. Bound that radius from
   the actual leaf positions and the smaller of the farthest corner distance
   and the enclosing child spheres [Dehnen (2000), eqs. 2–3](https://arxiv.org/pdf/astro-ph/0003209).
   Cache the larger of width and radius at mass build time. This avoids
   penalizing every small offset as in the alternative additive offset test
   [Dubinski (1996), eq. 2](https://arxiv.org/pdf/astro-ph/9603097).
   Cap the spatial opening angle at one to keep the target outside the
   enclosing sphere. Rebuild the bound when the masses change.
   A massless tracer contributes no field even at coincidence. It still
   feels the other particles. Share the pair factor between direct sums and
   opened leaves, retaining the singularity for a distinct coincident
   massive source at zero softening. For snapshot queries, promote target
   coordinates and lengths before unit scaling. Preserve borrowing at scale one.
   Reject negative and nonfinite lengths or opening angles. At an unsoftened
   massive source the external potential diverges to −∞ and the acceleration
   is undefined. A matched self term is excluded before evaluating either.
   The exact dipole about a mass centre vanishes. The stored mass centre
   can be rounded when coordinates share a large offset. At orders 2–5
   include that residual dipole in the potential as well as the force.
   Select the kernel and order once per target. Without particle metadata
   or periodic wrapping, two point queries can share packed source reads
   while accumulating in source order. For self gravity the serial solver
   and systems smaller than 512 particles use one radial factor per pair
   and a linear array of accumulators. Larger parallel runs assign each
   target to one worker to avoid concurrent writes.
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
derivatives. A common pair length is then exact. A midrange alone loses
the transverse force from a correlation of position with length. For mixed
nodes also keep the mass and first spatial moment weighted by the squared
source length z. Translate these moments with the same mass centres.
Retain the dipole of uniform children of mixed nodes and subtract s times
the ordinary dipole in the correction, even if it only reflects rounding.
This keeps the limit continuous as the lengths approach a common value.

Let l be the minimum z before applying the target floor t. Approximate
max(z,t) − s by λ(z − s) with λ = (b − a)/(b − l). This is the chord shifted
down by half its largest gap. Its maximum absolute error is λ(a − l)/2,
attained at the endpoints and the kink. Use the linear Taylor term for
the Plummer denominator as well as the zeroth term. Open unless

    Q = D² + s,    q = (b − a)/(2Q),    e = λ(a − l)/(2Q),
    q² + e + q (w/d)² ≤ η/2,    η = min(θ, 0.5)⁴ / 32.

Here w is the larger of width and enclosing radius, and d is the distance
to the mass centre. The last term is an accuracy safeguard motivated by
the leading omitted mixed quadrupole scale. It is a refinement criterion,
without a general spatial truncation bound.

For each pair, x = (max(z,t) − s)/(r² + s) satisfies |x| ≤ q ≤ 1/32.
With exact x the ratio of the linearized factor to the true one is
(1 − p x)(1 + x)ᵖ. The derivative is −p(p+1)x(1+x)ᵖ⁻¹. Integration and
the chord error bound give relative errors ≤ 2q² + 1.58e for force
(p = 3/2) and ≤ 0.4q² + 0.51e for potential (p = 1/2). This limits the
length approximation alone to 0.196% and 0.050%, respectively.

Write d for mass centre minus target, u = 1/√(d² + s), and B and C for
the sum and first spatial moment of m λ(z − s). The correction to the
potential through dipole order is u³(B − 3u² d·C)/2. Its acceleration
is −3u⁵[(B − 5u² d·C)d + C]/2. Monopoles omit C. The bound above precedes
spatial expansion. Truncation, including higher spatial moments of the
length correction, cancellations and net torque require direct checks.
Recompute affected tree measurements from the original inputs.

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
Use left-open, right-closed intervals on the physical clock. Recognize exact
endpoint equality in the recorded time unit too. A round trip from Myr to
Gyr and back can otherwise drop a final kick. Avoid a time tolerance that
would absorb an adjacent event.
[Cadiou et al. (2022)](https://arxiv.org/abs/2110.05384) illustrate why
spatial cancellation matters. [Kang (2026), preprint](https://arxiv.org/abs/2609.18343)
compares quadrature with endpoint changes. Test cadence, softening, membership
and force accuracy independently. Missing feedback, stress and external forces
cannot be inferred uniquely from non-closure.
