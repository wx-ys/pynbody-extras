# FEAT-0026 · Compare exact particle memberships on one snapshot revision

[ADR-026](../../adr/0026-particle-overlap-and-sublink.md) · [中文](zh-CN.md)

## Goal

An analyst can check how much of a subhalo belongs to a selected region, or whether all its stars lie in a host sample. A catalogue host link alone cannot answer these questions.

## Contract

`left.overlap(right)` works on snapshots, registered selections, members and catalogue objects with known membership. Both handles must belong to one open Database and share the same typed root identity, revision and particle count. Reads use validated descriptions or saved catalogue membership, including in read-only mode.

The immutable result reports unique particle counts and their intersection. Each fraction uses its own side as the denominator and returns `None` for an empty side. Subset and superset include equality. Only `same_sequence` accounts for order and multiplicity. The root represents its natural order implicitly. Unknown membership raises an error.

## Verification

[Pure tests](../../../tests/test_particle_overlap.py) cover duplicate indices, order, empty selections, typed identities and a large implicit root. [Database tests](../../../tests/test_database_overlap.py) reopen a read-only database with a forbidden particle loader, check a host with incomplete overlap and reject a damaged description. [Handoff](handoff.md)

## Outcome

The 12 overlap tests passed. The read-only host and subhalo comparison computed both fractions without loading particles.

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [Platform checks](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
