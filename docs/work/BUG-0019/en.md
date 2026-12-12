# BUG-0019 · Check gas fields selected through FamilyFilter against the native gas view

[中文](zh-CN.md) · [FEAT-0029](../FEAT-0029/en.md) · [TASK-0004](../TASK-0004/en.md) · [Handoff](handoff.md)

## Reproduction

Use `write_gadget` from `tests/test_particle_cache_gadget.py` in physical units. Compare `obj.load().gas["rho"].sum()` with `ParamSum("rho").filter(FamilyFilter("gas"))` on fresh loads. The nine-particle case tries SPH smoothing and fails. `u` raises `KeyError` while `mass` agrees. Both cache settings reproduce this.

For a silent mismatch, change only the dark matter count to 128 in both header counts and the datasets. Use `np.random.default_rng(4).uniform(0, 20, (128, 3))` for positions, unit masses, zero velocities and IDs 101–228. Preserve dataset units. The four gas particles give about 7.8402 × 10¹⁰ versus 2.4822 × 10⁹ Msol kpc⁻³. This sum checks field access only. It has no interpretation as an integrated density.

## Acceptance and verification

- [x] Start with a failing comparison of field values, units and root indices on both samples, with and without `db.particle_cache()`. Include a nested selection and a missing field.
- [x] Review when a stored family field takes precedence over derivation and how old result addresses should behave. Record the decision before changing the Calculator DAG or identity.
- [x] Exercise `manual` and `auto → auto → refresh` on a fresh database. Reopening must preserve pinned versions. On a fresh view select the same field as the native family.
- [x] Prevent a silent switch between saved fields and derived quantities. Check that a field collision fails before storage, with both cache settings.

## Outcome

[ADR-030](../../adr/0030-filter-family-views.md) records the approved native family view and signature version 1. The public mask, original selection order and duplicate members are preserved. Previous pinned receipts remain readable. The new signature prevents an automatic hit against earlier measurements. A read of an array held at both the root and the selected family raises `ValueError`. The failed result is never stored. The caller's root and unrelated fields remain available. Measure global and gas density on independent working views.

[PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) merged. The family-view, field-conflict and cache tests passed. [Verification](handoff.md)
