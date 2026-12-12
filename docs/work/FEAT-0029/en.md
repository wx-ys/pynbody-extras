# FEAT-0029 · Reuse validated snapshot data across isolated particle calculations

[中文](zh-CN.md) · [Decision](../../adr/0028-particle-cache.md) · [Guide](../../database.md#reuse-one-snapshot-across-batches)

## Goal

Many subhalos and calculator columns may need the same large snapshot. Reuse that raw input across serial batches while isolating every measurement. Keep the default loader call pattern and all saved result addresses.

## Acceptance criteria

- The user opts in with `with db.particle_cache() as cache`. Adjacent requests for one root, location and loader within the block need one load. Check current metadata once per request. An ambiguous replica still requires an explicit location.
- Replacing a root, revision, replica or loader invalidates the entry. A failed load or incorrect count cannot poison a later attempt. Clearing and scope exit release cache references. Nested blocks have independent counters and entries.
- Give each caller independent working arrays and properties. Preserve original root indices, repeated particles, family ordering, filename, units and halo identities. Check lazy family fields on a self-contained Gadget HDF5 example.
- Planning, collection and stored result hits require no particles. Manual and refresh modes may share raw inputs. Verify exact receipts on save and recovery, including a concurrent refresh.
- Read and validate one referenced Selection row per replay description. Preserve historic inline indices. Materialize decoded particle indices without re-encoding them. Retain the family-block checks in [ADR-016](../../adr/0016-replayable-particle-selections.md).

## Limits and outcome

The scope assumes stable files and loader settings. Each accessed field can need a full root-sized working copy. External references may keep a view alive. There is no background eviction, parallel worker sharing or new persistent schema. [Runnable example](../../branch_quickstart.py) · [Evidence](handoff.md)
