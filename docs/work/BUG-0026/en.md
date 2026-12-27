# BUG-0026 · Preserve projected velocity gradients under large common offsets

[简体中文](zh-CN.md) · [PR #170](https://github.com/wx-ys/pynbody-extras/pull/170) · [Projection decision](../../adr/0072-velocity-rings.md#projection)

## Context

The [64-bit Arm compatibility job](https://github.com/wx-ys/pynbody-extras/actions/runs/52101841215/job/161104436603)
failed the existing projected moment comparison at a line-of-sight
velocity offset of $10^{12}$. The maximum position-angle differences
were $7.65\times10^{-5}$ and $3.74\times10^{-5}$ degrees for the two
input precisions. The projected velocity kernels predate the halo changes.

## Goal

Preserve weak velocity differences before fitting an aperture gradient.
Keep the measurement definition, recipe identity, bin order, optional
native execution and existing test tolerances.

## Reproduction

Run `uv run --no-sync python -m pytest tests/test_projected_kinematics_native.py`
with a compiler that contracts a weighted product and its accumulation.
Compare a spatially constant velocity and a small, known linear gradient
under nonuniform particle weights.

## Acceptance criteria

- [x] Uniform velocity gives zero dispersion and an undefined kinematic axis.
- [x] A resolvable gradient survives a large common velocity offset.
- [x] Both input precisions pass the existing aperture comparison with
  and without the native kernels. Preserve near-zero means, inputs,
  zero-weight handling and the extreme-range fallback.
- [x] Include regression coverage for the original failures and the new controls.

## Outcome

[PR #170](https://github.com/wx-ys/pynbody-extras/pull/170) keeps one rounding
for the product before accumulating it, as in the grouped reduction.
For nearby velocities subtract the speed of a maximum-weight tracer,
accumulate the weighted differences and restore that speed. Use this
form when every positive-weight speed and the reference are within a
factor of two with the same sign, where subtraction is exact. Retain
the direct mean for wider samples. A pair at $\pm10^{12}$ and a central
tracer at 0.45 with weights 1, 1, 4 must give 0.3. Shifting this pair by
the central tracer in an intermediate version gave 0.3000163.

The correction applies to live pixels and pooled maps. The reference
for the centred dispersion, membership and aperture fit are unchanged.
Repeat affected projections from particle data. Replaying a rounded
velocity map cannot recover the discarded differences.

An isolated build with a fused multiply and add in the original numerator
reproduced both failures, affecting 54 and 60 of the 63 apertures.
The unchanged tolerance passes on the corrected kernel. In four controls
of 2,048 pixels each, compare against rational sums of the binary inputs.
The constant and cold-stream means agree exactly after rounding to
binary64. Maximum absolute errors for mixed velocities and opposed
streams are below $4.5\times10^{-16}$ in the input velocity unit.
The PR records full local and cross-platform results.
