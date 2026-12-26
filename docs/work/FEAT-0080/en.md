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

## Design notes

Use the existing optional pybind11 module. Keep units, mask alignment, radius
selection and replay in Python. Run both radial sweeps in one synchronous C++
call. Do not add a runtime dependency or a second solver.

## Test plan

Exercise analytic images, contaminated and missing samples, gradient failures,
input validation, recipe reconstruction, native loading and portable results.
Run repository checks and all tests. Review the numerical boundary before merging.

## Evidence for review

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
