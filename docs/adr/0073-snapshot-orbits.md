# ADR-073 · Detached potential expansions and orbital measurements

[简体中文](0073-snapshot-orbits.zh-CN.md) · [FEAT-0083](../work/FEAT-0083/en.md)

Proposed for human review. Extend the existing numerical kernel and measurement
boundaries of [ADR-038](0038-native-array-ownership.md) and
[ADR-067](0067-framework-boundaries.md).

## Scientific decisions

Use the discrete biorthogonal projection of [Hernquist & Ostriker (1992), §2](https://adsabs.harvard.edu/pdf/1992ApJ...386..375H).
Use a regular solid harmonic polynomial for each angular term, including at the poles.
Define the derivative of the central monopole cusp by symmetric limits and preserve
the dipole contribution. No automatic centring or implicit symmetry is justified for
every cutout. Match the scale to the half-mass radius when no scale was supplied.

Also support the finite-density Plummer basis of Clutton-Brock (1973). Its
monopole has a linear central force. Both bases share the same solid harmonics
and use different radial transformations, normalizations and half-mass scales.
The basis choice describes the central profile. It does not apply a softening
kernel to each input particle. Check inner forces separately against direct
samples when orbits approach the centre.

Permit separate mass components as in [Arora et al. (2024)](https://arxiv.org/abs/2407.12932).
Sample a softened potential on cylindrical rings with the existing gravity solver.
Interpolate each real azimuthal harmonic in R and z. Enforce a single axial value,
with a possible linear slope only for order one. Differentiate the same interpolant.
Reject an orbit outside this component's domain. Direct summation on independent
points is the reference for the selected masses and chosen softening.

Reuse both softening laws of the gravity solver. The cubic spline length
is its full support radius h. The central potential of a unit mass is
−2.8 G/h. A support radius of 2.8 times a Plummer length matches the
central potential but leaves different forces elsewhere. Preserve the
kernel with the coefficients. The sampling kernel and the interpolation
of the sampled field are independent choices.

Use a single inertial integration contract for static and rigidly rotating fields.
Advance physical time during the drifts of the symmetric compositions.
Compare the energy or Jacobi integral over the full run. A long tail of large
errors on eccentric test orbits motivates a high-order adaptive method with
uniform dense output. Retain its actual accepted steps independently of output
spacing. These measurements do not reconstruct the later live evolution.

Refine the continuous windowed projection and orthogonalize the extracted
modes by a joint fit, following [Laskar (2003)](https://arxiv.org/abs/math/0305364).
Report all leading lines, including unresolved axes. Resonance candidates and
two-window drift are diagnostics. Optional geometric and circulation checks in
the field axes reflect [Valluri et al. (2016), Appendix B](https://arxiv.org/abs/1512.03467).
They are conservative operational cuts, without any claim of exact dynamical
family membership or universal thresholds.

[Langford et al. (2026), §2](https://arxiv.org/abs/2605.12424) examine
relative azimuthal and vertical frequencies in units of the radial frequency
to select orbits in a barred galaxy. Expose this plane separately from the
classifier. Our diagnostic uses the dominant signed line in the selected
frame. Identifying the underlying fundamental frequencies and selecting
a population for a bar length measurement require additional checks.

## Implementation decisions

Keep the graph and store protocols unchanged. Use the established property and
single-source postprocessor roles. Store detached numerical arrays in trusted
Measurement records. A versioned coefficient archive contains only scalars and
numeric tables in fixed physical units. Never import types from the archive or
save a tree, callable, live snapshot or interpolation implementation.

A synchronous optional native kernel evaluates the same scalar potential and
analytic gradient for a batch of targets. Python owns conversion, selection,
fit, frame changes, integration and persistence. The kernel borrows stable
aligned arrays during a call and writes private double outputs. Keep the
independent array implementation to check parity and support systems without
the optional extension. Solvers and saved results must not depend on the
availability of this acceleration.
