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

## Boundaries

The softened finite-particle reference depends on kernel, length, source
selection and the tree approximation. SCF has no particle softening.
An independent spatial check on those same particles cannot identify
shot noise. A smooth target requires an external reference. Inspect
the scale, axial limits, near-zero forces, far field and Poisson residuals
where defined. An error budget for one task gives no bound for other orbits.
Only compare coefficients in a fixed chart and basis with matching units and
filter conventions. Keep private data and machine paths out of the release.
