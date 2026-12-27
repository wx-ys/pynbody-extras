# TASK-0035 · Local development, shared contracts and rolling work records

## Context

Baseline aef4c70 incorporates the halo, gas, torque and filament integrations. Independent work encounters large global inventories, cyclic metadata dependencies and cross-package access to selection and trajectory internals. A completed task can outlive its working context through incoming links.

## Goal

Make the cost of finding, changing and checking one scientific capability depend on its owners. Make the documentation lifecycle safe in parallel checkouts.

## Actual behavior

The package has 539 Python modules, 2,267 distinct internal runtime imports and three cyclic groups. The work tree has 48 expired items on December 28. Concurrent allocation reads only local documents.

## Expected behavior

One map leads to declarations, dependency and caller evidence, the relevant contracts and local checks. The live tree contains seven calendar days of completed detail and all unfinished tasks.

## Reproduction

Run the import graph with --cycles. Compare two worktrees allocating the same type. Try finding the consumers of a detached timeline by its public API alone.

## Non-goals

No automatic migration, remeasurement of archived observations, changes to the scientific estimators or merge without review.

## Acceptance criteria

- Test date boundaries, permanent identities, parallel reservations, shallow history and link integrity. Promote durable facts before pruning.
- Keep bilingual entry points small. Check discovery, extension ownership, private imports and direction, replay, units, coverage and validity.
- Measure four independent change paths on the baseline and the proposed tree. Verify targeted, integrated and release gates.

## Design notes

See ADR-079. Use current declarations and tests as query inputs. Preserve explicit calculator imports and host-scoped registration.

## Test plan

Check focused contracts first, then data, type checks, workflows, documentation, examples, generated artifacts and both distributions.

## Outcome

Architecture review is open in [PR #175](https://github.com/wx-ys/pynbody-extras/pull/175). The [decision](../../adr/0079-local-contracts.md) records ownership and advice for existing results. The [four exercises](../../design/locality.md) include evidence and limits. The database cycle is gone and the private import count fell from 742 to 661. The seven-day check retained both earlier unfinished items and removed 48 expired records after review. Calendar, reservation, registration, discovery, numerical, data and installation checks ran locally. Preserve the two remaining deferred groups as an explicit review boundary.

## Open questions

Architecture review required.
