# BUG-0037 · Stabilize particle crossings, abundance budgets and black hole feedback decisions

[Handoff](handoff.md) · [ADR-101](../../adr/0101-crossings-and-feedback.md)

## Scope

Stage 4, fourth batch. A sampled crossing, a chemical measurement and a feedback model each have their own physical interpretation. Preserve the existing estimators, time brackets and receipt information. Keep integer identities separate from measured columns.

## Acceptance

- [x] Recycling and first infall use the same strict spherical boundary for fixed or moving apertures. Verify all six axis permutations of (3, 4, 12), equivalent length units, nested radii, resolved neighbours, unobserved rows and gaps.
- [x] Retain wide auxiliary keys and query multiplicity across recipe and portable result replay. A missing particle has no usable key. Reject a lossy integer used as a continuous column.
- [x] Reject incomplete atomic mass overrides before calculation or serialization, including binned queries. Preserve number ratios of totals and mass averages of logarithms.
- [x] Require consistent per-particle element fractions accounting for source precision. Allow an unmeasured remainder.
- [x] Verify accretion state, inclusive boundaries, calibrated pivot replay and actual power across units. Preserve the independent use of Bondi rates for selection.
- [x] Update method versions, bilingual guidance, tests and generated inventories. Record verification limits.

## Method

Use manufactured tracks, independent element totals and Eddington rate controls on both sides of the switch. Compare direct execution, reconstructed plans and stored results. Do not infer the wind origin, metal source or energy deposited from these observables alone.

## Results for review

Run `uv run --no-sync python -m pytest tests/test_crossing_precision.py tests/test_chemical_feedback_inputs.py`. At 2 kpc and 0.002 Mpc the trajectory 0, 2, 0 kpc now gives one cycle in both cases. The old value in Mpc missed the cycle. The same surface supplies the outside observation for first infall. A parent ID of 2**63 + 1, formerly rounded down by one in a floating field, stays exact in key_fields.

A missing atomic mass no longer yields a spurious zero. A metal surplus on one particle is rejected even when a bin has enough total metal mass. With the example efficiencies, changing the input rate unit at the threshold previously changed power by a factor of 40. The new calculation marks the transition and consistently uses the inclusive high state. See [ADR-101](../../adr/0101-crossings-and-feedback.md) for method versions and interpretation limits.

All 66 new controls and 773 focused checks passed. Across 606 modules the full run passed 11052 cases with 11 optional pandas skips, covered separately. No external PostgreSQL run. See the [handoff](handoff.md).

## Review checks

Require exact conversion of sampled integer position and velocity components in the same range as physical scalar fields. A composition needs distinct names for its elemental fractions and optional total metallicity. Exercise nonfinite inputs to every transition parameter at both public entry points. Document how to reproduce the membership decision and where the sampled masks lose physical information.

## Integration

Merged in [#196](https://github.com/wx-ys/pynbody-extras/pull/196) at `333e88cf`. Crossing brackets, chemical inputs and the two feedback states match the independent controls. See the [integrated checks](../../design/measurement-replay.md).
