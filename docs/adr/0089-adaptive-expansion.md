# ADR-089 · Selecting a potential for a declared sample

[简体中文](0089-adaptive-expansion.zh-CN.md) · FEAT-0097 · Proposed for human review

## Decision

Keep the fixed fits, gravity solver, two SCF bases, cylindrical interpolant and
[orbit convention](0073-snapshot-orbits.md). An opt-in calculator produces the
same detachable PotentialModel with an additional quality record. Use a
single-source postprocessor for downstream diagnostics. Retain the parameters
and decision with the numerical field. The v1 reader and old recipe identities
remain valid. The calculator, storage and import protocols stay unchanged.

Rank a bounded list of candidates on named physical regions. Reserve a separate
sample for the chosen model when provided. Scale errors per region including
the azimuthal force and report zeros independently. Keep the fit and evaluation
work estimates independent of machine speed. Report measurements separately.
An unsuccessful search must say so. Each component uses disjoint input rows
in one pre-centred, oriented, unwrapped chart. Evaluate the combined field
before deciding, since small components can dominate a local torque.

The discrete projection is linear in mass. Reuse its leading subarrays only
for the same sources, origin, axes, basis and scale. Reflection constraints
zero excluded terms. Share gravity trees across opening angles and reuse
samples only for the same force law, solver settings and matching nodes.
Rebuild the spline for the actual grid. Its derivatives come from that spline.
Treat a grid edge as a hard boundary.

[Orbit superposition](0085-orbit-superposition.md) reuses one prepared
field across batches. Verify the fit once when preparing it. Preserve
the decision, settings identity and coverage of every saved track before
sampling residence times. Withhold unsupported families on both library
paths. Keep numerical integration validity and the scientific screen
separate so an investigator can still examine the affected columns.

## Evidence and alternatives

- [Weinberg (1996)](https://arxiv.org/abs/astro-ph/9511121) motivates estimating
  sampling variance before suppressing noisy modes. Use pair power and covariance
  in each real harmonic, preserving the phase of a retained pair. Allow explicit
  protection. The variance model assumes independent draws. Bootstrap the
  particles, never the force targets, and check against independent draws.
- [Lilley et al.](https://arxiv.org/abs/1802.03350) and their
  [two-parameter family](https://arxiv.org/abs/1804.11190) allow more density
  slopes. [Petersen et al.](https://doi.org/10.1093/mnras/stab3639) condition
  bases on a mass distribution. Both deserve a comparison if mixtures and
  physical scale changes leave reproducible biases. Conditioning also requires
  persisting the normalization and reference profile for cross-epoch work.
- [Vasiliev (2019)](https://arxiv.org/abs/1802.08239) uses radial splines as
  an alternative to summing radial orders. Thin disks motivate the existing
  cylindrical grid. [Wang et al.](https://arxiv.org/abs/2005.04807) test the
  choice of coordinate system for orbital analysis. Measure central and
  vertical gradients separately before attributing a bias to a radial basis.
- [Sanders et al.](https://arxiv.org/abs/2009.00645) motivate testing orbital
  fidelity. [Arora et al.](https://arxiv.org/abs/2407.12932) illustrate the
  consequences of imposing symmetry. Test asymmetric terms, trajectory
  phase, line changes and decision stability separately. No time interpolation
  or claim of physical trapping follows from this static experiment.

- [Lilley and van de Ven](https://arxiv.org/abs/2302.06944) derive bases
  from a self-energy inner product. A new family needs a normalization,
  projection and derivative check before a measured bias can justify it.
  [Foote et al.](https://arxiv.org/abs/2601.00946) choose a density objective
  sensitive to outer structure. Here the scientific target is acceleration.
  A global integrated density error can miss a weak torque in a single ring.

## Implications of the controls

The [analytic checks](../adaptive_validation.md) recover both rotated modes
in a positive, matched density. Finite independent realizations limit the
recovery. A softened sheet needs vertical resolution. The existing grid
resolves it as the source quadrature and knots are refined. These tests
support retaining the two analytic bases plus grids. At a limit of nine
coefficients the first menu had no radial refinement. It missed all five
[Dehnen profiles](https://doi.org/10.1093/mnras/265.1.250) in the check.
Add (4,0) and (8,0) at each matched scale, reusing the same projection.
These choices meet the outer force target and miss finer inner probes.
A fixed 64th radial order resolves the latter in the quadrature experiment.
The appropriate order for noisy central samples remains open. Consider a radial spline or
conditioned basis if the error persists with adequate sampling in the
appropriate geometry.

Use one volume-weighted gain per grid harmonic in a resampled fit. Independent
knot weights could introduce short-scale gradients. Grid resamples have
different masses and require fresh solvers. Report their extra work. Keep
the original grid and coefficients when bootstrap is disabled.

## Boundaries

The softened finite-particle reference depends on kernel, length, source
selection and the tree approximation. SCF has no particle softening.
An independent spatial check on those same particles cannot identify
shot noise. A smooth target requires an external reference. Inspect
the scale, axial limits, near-zero forces, far field and Poisson residuals
where defined. An error budget for one task gives no bound for other orbits.
Only compare coefficients in a fixed chart and basis with matching units and
filter conventions. Keep private data and machine paths out of the release.

## Solver calibration and stability boundaries

For an explicit `reference_theta="auto"`, choose the reference opening on
the selection audit alone. Small samples use direct summation. At larger N
try decreasing openings with independent force and optional torque limits,
retain the trials and fall back to direct if none passes. Recheck the
chosen reference separately on held-out regions. A failed validation
cannot trigger a new choice. Reuse grid coordinates across mass draws
and solver settings, with only one gravity query per height on the axis.
Report signed and absolute normalized relations across repeated frequency
maps. Reject comparisons in different declared frames.

A point mass at the chart origin with Plummer softening ε has the exact
potential −GM/√(r²+ε²). Store this as an existing zero-order Plummer
component with coefficient M and scale ε. Projecting a delta function
onto the unsoftened SCF basis uses a different normalization. Label the
exact option `central_mass` in the decision. Require the specified kernel,
a common positive length and zero displacement for all positive masses.

## Native angular range

A compact companion with 0.07% of the central mass at 8 kpc exposes
a limitation of the previous ceiling. With 0.25 kpc Plummer softening,
384 angular samples and an independent off-knot ring, the existing
NumPy spline at m=32 gives a vector P95 of 2.61% and a tangential P95
of 76.74%. At m=128 these fall to 0.24% and 7.09%. Increasing the
sampling at m=32 alone leaves the bias. This finite-particle experiment
justifies accepting higher **explicit** orders for the same representation.

Widen the dimension check of the existing native loop to 257 real
amplitudes. Its scalar recurrence and stencil require no order-sized
scratch storage. Keep the previous default and automatic candidates.
Block the NumPy reference by the number of gathered cell coefficients.
The grid, compiled spline and evaluation work still grow with m.
Rebuild the native extension for the wider range. A high-order fit can
follow particle noise and requires independent checks of the angular
sampling, meridional knots and physical force law.
