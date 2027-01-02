# BUG-0034 · Preserve scientific decisions across sampling, ordering and execution backends

[Handoff](handoff.md) · [ADR-098](../../adr/0098-scientific-decisions.md)

## Scope

Stage 4 of the architecture review. Use the same scientific inputs with a different compilation path, output stride, formation clock, row order, channel subdivision or projection backend. Verify the outcome against a physical or independently calculated reference. Keep calculations on pynbody arrays and retain the existing scientific definitions.

## Acceptance

- [x] Dynamics. Preserve fitted field quality and central singularities through compilation. Check sample bounds at completed integration steps even when only a subset of outputs is saved. Distinguish a smooth core and a valid in-range orbit from a rejected field and a missed crossing.
- [x] Stellar histories. Check each stellar ID across the measured timeline, including disappearance and reappearance. Compare formation clocks with the observed intervals. Keep equivalent unit boundaries consistent in component histories, migration and formation cohorts. Reject conflicting membership.
- [x] Mass accounting. Use the same stable summation for tied formation times and binned totals. Check metal masses against their own gas particles. Verify clump membership and mass cuts under row permutation and reject missing structural labels.
- [x] Observables and products. Preserve the first crossing of a cumulative absorption fraction through gaps and channel subdivision. Keep compensated signed projections through the public Python and accelerated paths. Prevent ambiguous photometry summaries from silently replacing fitted values.
- [x] Advance affected recipe versions, document changed conclusions and preserve historical pinned reads. Test analytic and boundary cases, negative controls and portable replay. Record integration results and limitations before review.

This batch does not certify every scientific method, reconstruct missing clocks or prove accuracy between integration steps.

### Review controls

Carry the original float32 scale for sampled scalar fields through stacking and portable storage. Compare cohort and migration boundaries at the same stored precision. Never guess that a promoted double was a single. Test the initial orbit point, inconsistent stellar rebirth after a gap and the declared linear velocity map across a wide channel.

## Evidence

The initial 28 controls contained 21 failures. Sparse storage hid a 0.0201 kpc peak outside a 0.02 kpc sample, a row permutation moved the half-mass time from 0.1 to 0.9 Gyr and splitting a channel moved the 5% crossing over a gap. The new cases retain the neighboring valid orbits, dates and thresholds. We verified the same per-shell integral with and without detailed light-cone segments.

Before PR review the locked environment passed 599 focused cases and 10867 tests across the full suite. The 11 optional pandas skips were covered in a separate run of all six modules. No external PostgreSQL run. See the [handoff](handoff.md) for execution details.

Review the decision and impact table in ADR-098. Use the original scientific inputs to recompute affected recipes. Keep the pinned historical values for comparison.

## Integration

Merged in [#193](https://github.com/wx-ys/pynbody-extras/pull/193) at `232af3c4`. The orbit and stellar clock checks preserve validity decisions across the tested numerical paths. See the [integrated checks](../../design/measurement-replay.md).
