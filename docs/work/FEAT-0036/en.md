# FEAT-0036 · Measure star formation, feedback, event histories and projected diagnostics

[中文](zh-CN.md) · [Verification](handoff.md)

## Acceptance criteria

- [x] Reconstruct formation histories with physical time bins, quantified formation times and recent specific and absolute rates. Support radial histories and common spatial bins for gas, young stars and depletion time. Keep formation mass distinct from surviving mass.
- [x] Measure signed two-sided disk winds by height and phase. Normalize outward mass and metal transport by an independent SFR. Preserve zero rates and unknown ratios.
- [x] Compare branch observations at physical time offsets with directional choice, tolerance, missing data and receipts. Stack events across histories and identify sustained quenching and rejuvenation.
- [x] Measure projected velocity moments, aperture spin and rotation support, kinematic position angle and misalignment. Preserve additive moments across spatial mixing.
- [x] Convert supplied physical number densities or explicit abundance fractions to column maps and measure area coverage versus projected radius.
- [x] Measure spectroscopic-like temperatures, weighted temperatures and radiation-weighted velocity moments on hot gas with explicit selection and weights.
- [x] Exercise analytic limits, real snapshot fields, physical units, recipe replay and offline products. Run the full local suite.

## Scope

Use the existing scientific properties, filters, frame transforms, bin geometry, Pipeline and detached StudyTable. Preserve the core runtime, database schema and dependency set. Users select the physical model and supply its fields. No implicit table downloads.

## Outcome

[PR #76](https://github.com/wx-ys/pynbody-extras/pull/76) merged on 2026-12-20 (`200f506`). [Verification](handoff.md)

The [examples](../../formation_and_feedback.md) connect the six measurements
and explain their weighting, input and coverage conventions. See the
[local verification record](handoff.md) for the regression and snapshot checks.
