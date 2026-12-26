# ADR-035 · Cartesian ray and spectral projection kernels

Original proposal / 原提案 · [FEAT-0046](../work/FEAT-0046/en.md) · Implementation merged / 实现已合并 · [PR #86](https://github.com/wx-ys/pynbody-extras/pull/86)

## Decision

Use the optional pybind11 measurement module from [ADR-034](0034-particle-measurement-kernels.md).
Keep units, camera construction, cosmology, grid alignment, particle selection
and recipe identity in Python. The new kernels borrow aligned native-endian
arrays with explicit strides and release the GIL for numerical loops. An
installation without these bindings retains the Python algorithms.

### Cartesian rays

Shoot batches of up to 4,096 finite segments. Sort face crossings, coalesce
near-coincident cuts using the existing eight-epsilon rule, and locate each
chord by its midpoint. Preserve periodic images, grid axis order, the last-face
flags and the first maximum along the ray. Read float32 and float64 fields and
weights directly and promote individual samples to float64. Use compensated
sums and a second pass over the usable samples for central variance. Reuse
the cut and sample buffers across rays. Memory for these buffers scales with
the most heavily intersected ray in the batch.

Replay an individual ray with the ordered NumPy reductions if either the
signed integral or weighted sum is smaller than one thousandth of the sum
of absolute terms. This guards against cancellation that amplifies rounding
differences. For image variances estimate a mean error of 64 times machine
epsilon times the absolute mean. Replay when the square of this estimate
exceeds 1e-14 times the larger of one and the variance. These heuristics
do not establish strict error bounds.

Regular light-cone shells without segment records reuse this operation.
Scale each chord for proper path length before reduction. Keep empty shells
at zero during summation, then report NaN where there is no valid length.
Adaptive leaf grids, ordered segment records, individual grid rays and
radiative transfer continue to use their existing tracers.

### Position-position-velocity cubes

Pass the original pixel vector with its outside sentinel. Use a zero-stride
view for a constant instrumental width. Deposit zero-width lines first, in
particle order, including the last right edge. Then integrate each Gaussian
over the supplied channel boundaries, with no cutoff or redistribution of
flux outside the window. Use SciPy's existing compiled `ndtr` in place on
blocks of at most 262,144 doubles or one spectrum if it is larger. Adjacent
channels share one CDF value per edge. Save the extra positive argument at
the change of sign so both sides of that channel round as in the reference.
Round each weight times channel fraction before adding it to the output.

## Alternatives and consequences

The pynbody 2.8.0 SPH renderer (`pynbody/sph/_render.pyx`) scatters particles
with smoothing kernels into float32 images. Its neighbourhood search does
not compute finite cell chords or integrate channel probabilities. Reusing
either algorithm for these measurements would change the physical estimator.
Follow its array-based approach and reuse the project's existing build and
unit handling. This requires no new runtime dependency or public option.

Ray reduction order can change the last floating-point bits. Keep the
ordered reference for numerical checks and exceptional inputs. The spectral
path retains the original CDF and accumulation order. No synthetic grid timing
predicts the cost of a particular simulation or adaptive mesh.
