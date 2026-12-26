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
calls gave the following medians while other local checks were running.

| Input | Photutils 3.0.0 | Native | Max absolute Δeps | Max relative Δintensity |
| --- | ---: | ---: | ---: | ---: |
| Exponential disc | 2043.63 ms | 10.20 ms | 1.16e-5 | 2.12e-6 |
| Gaussian noise σ = 0.001 added | 1894.13 ms | 9.01 ms | 4.56e-5 | 9.94e-5 |

The two public workflows compute different diagnostics. Photutils also
measures aperture fluxes and geometry uncertainties. These timings apply
only to the examples above.
