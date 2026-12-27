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
   information. Preserve existing external test-particle defaults.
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

## Time and transport

Use a detached analysis over measured values or a Study timeline. Preserve
exact IDs, explicit missing outputs and provenance. An ID need not trace a gas
parcel across mass exchange or refinement. Use the finite product rule
Δ(m j) = mean(m) Δj + Δm mean(j) for persistent rows. Report entries and exits
separately. An independent outward flux enters the volume budget with a minus
sign and replaces the discrete exchange estimate. Pressure and magnetic stress
are tractions on the volume. Include either recorded impulses or integrated
rates for each channel, never both. Preserve unassigned discrepancies.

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

[Trapp et al. (2024), §2.2](https://arxiv.org/html/2405.01632v2) distinguish
instantaneous accelerations from contributions accumulated on individual kicks.
[Cadiou et al. (2022)](https://arxiv.org/abs/2110.05384) illustrate why
spatial cancellation matters. [Kang (2026), preprint](https://arxiv.org/abs/2609.18343)
compares quadrature with endpoint changes. Test cadence, softening, membership
and force accuracy independently. Missing feedback, stress and external forces
cannot be inferred uniquely from non-closure.
