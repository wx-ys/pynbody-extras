# FEAT-0081 · Fit radial velocity harmonics and accelerate projected kinematics

[简体中文](zh-CN.md) · [Issue #157](https://github.com/wx-ys/pynbody-extras/issues/157) · [Decision](../../adr/0072-velocity-rings.md)

## Context

A cumulative velocity gradient cannot distinguish a radial twist from a reversal of rotation.
An IFU velocity image and a projected particle map should support the same measurement.

## Goal

Provide a fixed-centre mean-velocity Kinemetry ImagePost. Speed up the existing
projected moments and aperture statistics without changing their physical definitions.

## Acceptance criteria

- [x] Fit PA and q per semimajor axis. Recover a twist, a counter-rotating core, a systemic offset
  and an injected fifth harmonic. Retain signed coefficients, k1, k5 and k5/k1.
- [x] Preserve nonuniform and reversed axes, units, coverage, inclusion masks and optional
  velocity errors. Flag missing arcs, weak rotation and unconstrained q.
- [x] Allow repeated IFU bin measurements to share an error source. Check detector
  and grouped error propagation independently against a matrix calculation.
- [x] Share detector interpolation and harmonic solves with isophotes while keeping their
  distinct angular parameters and objectives. Recheck the original isophote contracts.
- [x] Expose a typed profile from ImageData, a registered Post and replayable image plans.
  Support direct projection images and portable storage with no drawing dependency.
- [x] Compare accelerated particle and aperture kernels with the existing fallback, including
  cold streams, empty pixels, boundary centres, arbitrary weights and degenerate angles.
- [x] Reduce sorting time for large projections with compact labels. Preserve all NumPy
  membership decisions, stable row order and pointer-sized output indices.
- [x] Verify analytic results independently, time both measurements, exercise a local galaxy
  and document reproducible usage, numerical conventions and limits in both languages.

## Design notes

Use [Krajnović et al. (2006), §§3–4](https://doi.org/10.1111/j.1365-2966.2005.09902.x)
and the [author's examples](https://www.aip.de/en/members/davor-krajnovic/kinemetry/)
as references. Use a separate implementation. Keep external code and data out of the repository.
Do not infer the number of physical components from one ratio.

## Test plan

Exercise analytic and masked velocity fields, NumPy least squares, projection parity,
Post binding, replay, type checking, storage, the full suite and local timing.
Submit native and framework decisions for human review.

## Verification

See the [guide](../../kinemetry.md) for the API and conventions. The first run of
the new tests failed in 39 cases, including the missing ImagePost, velocity
image adapter and native routines. The final tests cover the directed PA
across zero, a reversal, masked arcs, independent least squares, correlated
errors within a bin, recipe replay and ill-conditioned projection data.

A second synthetic disc combined a smooth twist, a counter-rotating core
and a localized fifth harmonic. Refining only the best coarse trial produced
q errors over 0.07 on 454 of 2,916 test rings across six axis ratios and
27 orientations. Refining competing starting shapes reduced this count to
zero on the same fields. The largest q error was 0.033. The central reversal
itself is tested separately as a weak-rotation case.

On Windows x64 with CPython 3.11, NumPy 2.3.5 and four OpenMP threads,
`benchmarks/compare/kinemetry.py --repeats 7 --stress` measured a median 1.96 ms
for seven free ellipses on the analytic disc. The maximum differences from
the [MAGPI Python variant](https://github.com/r-bagge/MAGPI_kinematics/blob/7bcba4391649b45131c63a92a0a3e154487ddde9/kinemetry.py#L667-L763)
were 0.010° in directed PA, 0.00059 in q, 0.075 km/s in k1 and 0.000106
in k5/k1 after matching angle conventions. The interpolators and samplings
differ. These numbers apply only to this example.

An alternating local timing comparison used ten warm measurements per path,
a 128 × 128 map and 48 apertures. The median time for a complete particle
projection fell from 239.5 ms to 90.2 ms. The count, weight, velocity, dispersion and RMS velocity maps
agreed elementwise. The largest absolute difference in
lambda_R was below 8 × 10⁻¹⁶. With a 10 km/s rotation floor the face-on
projection flagged all 27 rings as weak. At inclinations of 30°, 60° and
80° all 27 rings passed the coverage and amplitude cuts.

The [MaNGA DR17](https://www.sdss4.org/dr17/manga/manga-data/data-access/)
MAPS checks used stellar and Hα velocities for 7443-12703 and 8485-12704.
Reversing both the detector coordinates and input arrays preserved the fits.
In each galaxy 7 of 16 stellar rings were valid with q away from a limit.
For the first galaxy at 12.5 arcsec, 1,200 noise realizations
at fixed geometry gave a k1 scatter of 1.86 km/s. Propagating shared
stellar bins gave 1.92 km/s. Treating every pixel as independent gave
1.57 km/s. This check excludes refitting geometry and inter-bin covariance.
No data, local maps or external source files are distributed.

## Outcome

[PR #158](https://github.com/wx-ys/pynbody-extras/pull/158) integrates the velocity
solver with the parallel isophote fitter from [PR #160](https://github.com/wx-ys/pynbody-extras/pull/160).
Both use the same detector and harmonic system. Isophote iterations reuse the
factorization only for an unchanged, fully retained set of angles. Weighted
velocity fits build their own system for each trial.

The combined OpenMP build passed 248 focused tests. A separate serial build
passed all 196 isophote, Kinemetry and native projection cases. On 12 saved
velocity maps, all 28 profile columns matched the earlier velocity fits
byte for byte across 280 rings. Six photometric profiles matched the earlier
measurements in all 35 columns and sampled coordinates with one thread,
four threads and automatic scheduling.
