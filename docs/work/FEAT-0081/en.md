# FEAT-0081 · Fit radial velocity harmonics and accelerate projected kinematics

[简体中文](zh-CN.md) · [Issue #157](https://github.com/wx-ys/pynbody-extras/issues/157) · [Decision](../../adr/0072-velocity-rings.md)

## Context

A cumulative velocity gradient cannot distinguish a radial twist from a reversal of rotation.
An IFU velocity image and a projected particle map should support the same measurement.

## Goal

Provide a fixed-centre mean-velocity Kinemetry ImagePost. Speed up the existing
projected moments and aperture statistics without changing their physical definitions.

## Acceptance criteria

- [ ] Fit PA and q per semimajor axis. Recover a twist, a counter-rotating core, a systemic offset
  and an injected fifth harmonic. Retain signed coefficients, k1, k5 and k5/k1.
- [ ] Preserve nonuniform and reversed axes, units, coverage, inclusion masks and optional
  velocity errors. Flag missing arcs, weak rotation and unconstrained q.
- [ ] Share detector interpolation and harmonic solves with isophotes while keeping their
  distinct angular parameters and objectives. Recheck the original isophote contracts.
- [ ] Expose a typed profile from ImageData, a registered Post and replayable image plans.
  Support direct projection images and portable storage with no drawing dependency.
- [ ] Compare accelerated particle and aperture kernels with the existing fallback, including
  cold streams, empty pixels, boundary centres, arbitrary weights and degenerate angles.
- [ ] Reduce sorting time for large projections with compact labels. Preserve all NumPy
  membership decisions, stable row order and pointer-sized output indices.
- [ ] Verify analytic results independently, time both measurements, exercise a local galaxy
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
