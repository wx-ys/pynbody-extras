# FEAT-0029 · Reuse validated snapshot data across isolated particle calculations

[中文](zh-CN.md) · [Decision](../../adr/0028-particle-cache.md) · [Guide](../../database.md#reuse-one-snapshot-across-batches)

## Goal

Many subhalos and calculator columns may need the same large snapshot. Reuse that raw input across serial batches while isolating every measurement. Keep the default loader call pattern and all saved result addresses.

## Acceptance criteria

- [x] The user opts in with `with db.particle_cache() as cache`. Adjacent requests for one root, location and loader within the block need one load. Check current metadata once per request. An ambiguous replica still requires an explicit location.
- [x] Replacing a root, revision, replica or loader invalidates the entry. A failed load or incorrect count cannot poison a later attempt. Clearing and scope exit release cache references. Nested blocks have independent counters and entries.
- [x] Give each caller independent working arrays and properties. Preserve original root indices, repeated particles, family ordering, filename, units and halo identities. Check lazy family fields on a self-contained Gadget HDF5 example.
- [x] Planning, collection and stored result hits require no particles. Manual and refresh modes may share raw inputs. Verify exact receipts on save and recovery, including a concurrent refresh.
- [x] Read and validate one referenced Selection row per replay description. Preserve historic inline indices. Materialize decoded particle indices without re-encoding them. Retain the family-block checks in [ADR-016](../../adr/0016-replayable-particle-selections.md).

## Limits and outcome

The scope assumes stable files and loader settings. Each accessed field can need a full root-sized working copy. External references may keep a view alive. There is no background eviction, parallel worker sharing or new persistent schema. [Runnable example](../../../examples/follow_branch.py) · [Evidence](handoff.md)

In the synthetic Tipsy example, loads fell from 20 to one and both columns agreed. [BUG-0019](../BUG-0019/en.md) covers gas fields through `FamilyFilter` with caching on or off.

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [Platform checks](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
