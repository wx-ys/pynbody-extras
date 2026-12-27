# FEAT-0080 · Fit elliptical isophotes on measured and planned images in C++

[简体中文](zh-CN.md) · [Issue #154](https://github.com/wx-ys/pynbody-extras/issues/154)

## Context

The threshold measurement integrates pixel areas. A radial light profile requires
iteratively fitting separate ellipses, which is expensive in Python.

## Goal

Offer `fit_isophotes` on ImageData and ImagePlan. Follow the
[Photutils method](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#algorithm-notes)
for bilinear sampling, harmonics and geometry updates.

## Acceptance criteria

- [x] Recover known centres, ellipticities, orientations and light profiles on rotated images.
- [x] Retain axis and intensity units, handle exclusions, fixed geometry and failed rings explicitly.
- [x] Match direct, registered and replayed results. Preserve the threshold operation.
- [x] Compare numerical agreement and speed on the same radii with Photutils.
- [x] Return an IsophoteList of Isophote rows. Support named arrays, integer and slice selection, iteration, nearest-radius lookup and plotting a single ring.
- [x] Export both result types from pynbodyext.imaging.image and share the same classes with pynbodyext.plot.image.
- [x] Expose geometric and harmonic uncertainties, retained sample positions and aperture diagnostics. Preserve result types and units through portable storage.

### Revision for correlated samples and almost circular rings

- [x] Use the [Photutils 3.2.0 source](https://github.com/astropy/photutils/tree/3.2.0/photutils/isophote)
  as the reference for shared bilinear pixels. Verify uncertainties against an
  independent covariance calculation, including rejected samples. Supersede
  the prototype independent-sample error checks while retaining their coverage.
- [x] Stabilize shape updates near zero ellipticity without relaxing the
  stopping tolerance. Keep fixed parameters fixed and distinguish undefined
  position angles. Check convergence on synthetic sources with known shapes.
- [x] Recheck a noisy gradient after a sharp drop in slope within one fit.
  Propagate the actual separation used for the measured gradient.
- [x] Reuse the same local face-on map and radii. Compare both C++ revisions
  and the new Photutils release on errors, stopping codes, timings and profiles.
  Keep simulation data and local plots outside source control.
- [x] Use version 3 of the Post for the revised solver. Keep existing profile
  values readable without silently recomputing their uncertainties.

### Solver controls and default workflow

- [x] Use Post version 4 for measured images and plans. Expose
  automatic, single-term and simultaneous geometry updates plus polar and
  eccentric-anomaly sampling. Preserve these choices in replay.
- [x] Keep the default usable without a starting ellipse. Respect fixed
  parameters, including zero ellipticity with a specified position angle.
  Keep explicit iteration limits and convergence criteria.
- [x] Retain the conditional mean error and also estimate the uncertainty
  from refitting geometry at fixed radius. Preserve existing saved values.
- [x] Reduce native sampling and shared-pixel overhead. Compare the new
  default and explicit choices on common inputs with quality checks.

## Design notes

Use the existing optional pybind11 module. Keep units, mask alignment, radius
selection and replay in Python. Run both radial sweeps in one synchronous C++
call. Do not add a runtime dependency or a second solver.

## Test plan

Exercise analytic images, contaminated and missing samples, gradient failures,
input validation, recipe reconstruction, native loading and portable results.
Run repository checks and all tests. Review the numerical boundary before merging.

## Outcome

[PR #156](https://github.com/wx-ys/pynbody-extras/pull/156) merged at
`26bbb9c`. The full local run passed 8068 tests with 11 skips. All five
hosted jobs passed. The rebuilt main checkout passed 129 focused tests.
[TASK-0033](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0033/en.md) tracks subsequent performance work.

## Evidence for review

### Post version 4

All six combinations of sampling and correction method recovered the
known geometry of the rotated test disc. An independent dense calculation
checks the linearized mean error on masked arcs with partial parameter
locks. For 500 Gaussian noise realizations of one model, the observed
scatter of the refitted mean divided by the RMS formal error was 1.97
using int_err and 1.03 using int_err_fit. At fixed geometry it was 0.97.
The same two public benchmark discs again converged at all 28 radii in
290 iterations, with maximum absolute ellipticity difference below 4.1e-15.

### Post version 3

The [Photutils 3.2.0 source](https://github.com/astropy/photutils/tree/3.2.0/photutils/isophote)
provides the reference for bilinear covariance. On both discs below with
CPython 3.12.16, each solver converged at all 28 radii in 290 iterations.
Three warmed runs gave median times of 12.34 and 13.71 ms for C++, and
156.34 and 157.55 ms for Photutils. The largest absolute ellipticity
difference was 4.06e-15 or less. Native centre, ellipticity and angle
errors agreed with the separate weighted pixel projection using SVD to
within 4.3e-13 relative. In a local sweep over three analytic profiles,
six ellipticities from 0 to 0.03 and 15 radii, the number of converged
rings increased from 235 to 270 out of 270. These checks do not calibrate
particle noise or the effect of fitting the geometry on mean intensity.

### Historical results for Post version 2

See [ADR-071](../../adr/0071-native-isophotes.md), the [guide](../../isophotes.md)
and the [comparison script](../../../benchmarks/compare/fit_isophotes.py).
On Windows with CPython 3.11.15, both implementations converged at all
28 radii of each 257 × 321 disc in 290 iterations. Five warmed public
calls gave the following medians, including typed profiles, error
estimates, aperture sums and retained coordinates.

| Input | Photutils 3.0.0 | Native | Max absolute Δeps | Max relative Δintensity |
| --- | ---: | ---: | ---: | ---: |
| Exponential disc | 1168.14 ms | 6.44 ms | 1.16e-5 | 2.12e-6 |
| Gaussian noise σ = 0.001 added | 1143.72 ms | 7.83 ms | 4.56e-5 | 9.94e-5 |

The 34 numerical properties of Photutils 3.0.0 are available on the
profile and each ring. Errors can differ substantially. At a radius of
16.42 pixels on the noisy disc, Photutils reported an ellipticity error
of 0.000116 and the native fit reported 0.000397. Recomputing the
least-squares covariance by singular value decomposition (SVD) on each
fit's own samples gave 0.000397 for both. Across both discs the native
ellipticity and angle errors agreed with the independent SVD to within
6e-13 relative. This checks the projection under the independent-sample
assumption. It does not establish coverage under correlated noise.
