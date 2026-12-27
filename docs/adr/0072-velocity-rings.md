# ADR-072 · Velocity rings and projected moments

[简体中文](0072-velocity-rings.zh-CN.md) · [FEAT-0081](../work/FEAT-0081/en.md)

Proposed for human review. Extends [native array ownership](0038-native-array-ownership.md)
and [isophote fitting](0071-native-isophotes.md).

## Measurement

Accept a detector image of the first LOS moment. Use a fixed centre and independent
radii as in [Krajnović et al. 2006, §§3, 4.2–4.3](https://doi.org/10.1111/j.1365-2966.2005.09902.x).
Share axis validation, bilinear sampling, masks and small harmonic systems.
Photometry keeps its angular options and gradient corrections. Sample velocity at
uniform eccentric anomaly. Search PA and flattening for the minimum norm of A1, A3
and B3, then fit the intercept and odd orders through five. Neither B1 nor the
fifth harmonic is a geometry penalty. Keep a signed reference axis and distinguish
the receding side from the undirected cumulative gradient PA.

On complete rings start bounded Gauss–Newton refinement at the best grid
point. If needed, retry the best PA for each remaining trial q in order of
increasing loss. An ellipse crossing a reversal can give a competing local
minimum. Stop trying other starts when the residual norm falls below
10⁻⁴ of the absolute velocity difference across the major axis. This test is
independent of systemic velocity. Use direct search on incomplete or nonsmooth
rings. Check sample count and rank at every trial. Apply the user's coverage
threshold to the chosen ellipse only.
A threshold applied to trial geometry can artificially stretch a ring around a hole.

The default noise model assumes independent detector pixels. An IFU map may
repeat a single velocity measurement at every pixel of a spatial bin. Optional
`error_bins` labels group its contributions before squaring both in the sample
variance and the coefficient covariance. They neither pool nor resample velocities.

Run the profile in one synchronous C++17 call. Python owns axes, conversion context,
unit restoration and the ImagePost settings. Retain failed rows. Make external
velocity maps usable without a particle snapshot. Restore measured profiles through
a trusted visual value factory without loading Matplotlib or executing native code.
Keep the external Python implementations out of both the runtime and the repository.

## Projection

Continue to use the established Cartesian membership, tracer validation, units,
PSF mixing and detached selections. Accelerate the repeated grouped moments and
cumulative apertures. Preserve a centred population dispersion and a free intercept
in the velocity plane. Fall back to the established NumPy path for an absent
binding or unsafe numerical case. Retain the original scientific recipe identities.
Expose velocity through the existing ProjectionImage conversion, with one transpose.

Profiling a 128 × 128 projection showed that stable sorting dominated the full call.
Retain [NumPy bin assignment](0037-bin-assignment-and-direct-gravity.md).
Use compact unsigned sort keys only when the count vector proves every accepted
label fits. Keep original row indices, offsets and labels at their existing widths.

## Scope

The first version accepts sampled 2-D maps. It does not triangulate irregular
point catalogues or infer a moving centre, inclination or component count.
Coverage, degeneracy and amplitude diagnostics matter particularly near a reversal.
Interpret conditional measurement errors separately from PSF and bin correlations.
