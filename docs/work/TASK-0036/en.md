# TASK-0036 · Delegate snapshot I/O and particle fields to pynbody

## Context and goal

The user requested a repository-wide review from main 013162a. Give pynbody ownership of simulation loading, arrays, family views, units, dependencies and caches. Keep scientific choices, composition, provenance and analysis products in pynbodyext.

## Reproduction and expected behavior

The AREPO product module opens shards, selects particle types and scales columns independently. It has no lazy SimSnap entry point. Check the installed reader and derive a stored-species mass on a mixed snapshot. Verify the same rows through an intersection, a different snapshot and a repeated selection. Preserve the streaming contract, downstream results, unit context and exact IDs.

## Acceptance criteria

- Audit readers, containers, field access, units and low-level dependencies. Record reuse, adaptation and retained boundaries, including non-snapshot formats.
- Use pynbody's loading and extension interfaces for AREPO. Exercise shard checks, mapped fields, six types, winds, constant masses, a/h, lazy reads and bounded selection.
- Expose appropriate parameter-free per-particle quantities with native derivation and one scientific implementation. Test order, conflicts, invalidation, missing inputs, families, analytic values, conservation and calculator agreement.
- Keep stored-only contracts consistent across a cold read, a warmed native model and a database fork, including identity, simulator flags and supplied vectors. Permit opted-in scalar gas fields in measurements that accept particle quantities.
- Compare real AREPO/TNG data, multiple epochs, memory, read behavior, persistence and integration. Update bilingual guides, local instructions and generated outputs. Run the full checks and submit an independent PR for human review.
- Check sustained use across epochs. After a reproducible increase in allocations on the locked h5py 3.15.1, verify the upstream registry fix, exclude affected releases and repeat validation against the new lock without raising the existing minimum version.

## Non-goals

No change to scientific model defaults, historical observations, unrelated agent work or integration into main. Keep explicit models and reference frames in calculators.

## Test plan and outcome

The [decision and ownership audit](../../adr/0080-snapshot-boundary.md) and [local guide](../../../pynbodyext/snapshots/README.md) cover the opt-in reader, derived arrays and retained product boundaries. Native loading and per-family input checks now share one column contract with the bounded reader. Stored-only checks and copy-on-access fixes apply to existing consumers too.

On a public AREPO box and ten TNG zoom outputs, 34 comparisons against the old stream preserved all ID values, shapes, dtypes, units and order. Of 299 field streams, 296 were bitwise identical. Three density streams differed by at most 4.14 × 10⁻¹⁶ in relative value. All 242,608,332 material ID rows across the eleven snapshots matched their bounded streams. Six gas quantities were checked on 39,840,199 rows across four outputs. The relative residual of mNeutral + mHII = mH stayed below 2.23 × 10⁻¹⁶ for the complementary definition. See the [benchmark](../../../benchmarks/README.md) and [handoff](handoff.md) for methods and release checks.

The five offline TNG50-1 subhalos contained 10,618,229 type-4 rows, including 46 winds. Both filter orders and both import orders with AnastrisTNG preserved the expected quantities and existing registrations. A fixed seed exercised 125 partial selections. Editing 90 combinations of input, view and copy confirmed dependency invalidation.

In 36 passes over ten real outputs, open HDF5 files and live snapshots returned to zero after each collection. From the first pass to the last, allocated Python blocks rose by 3,585,195 on h5py 3.15.1, by 14,672 with the upstream registry fix and by 574 with the default unit basis also shared. These are local allocator observations. Rerun the [repeated-open diagnostic](../../../benchmarks/README.md) on dependency upgrades.

Review the 2.8 reader, unit and family promotion hooks, the rounded AREPO normalization, the stored-input distinction and loader identity before merging.

[PR #176](https://github.com/wx-ys/pynbody-extras/pull/176) carries the final test counts and platform results. The focused suites passed 755 cases on Python 3.11 and 352 on Python 3.14 with one native-only case skipped. Isolated installs of both wheels read the public snapshot and verified fork isolation. After integration, check the resulting main before closing this item.
