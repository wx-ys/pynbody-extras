# FEAT-0031 · Align study timelines and measure galaxy structure across simulations

[中文](zh-CN.md) · [Handoff](handoff.md)

## Goal

Compare objects across simulations with different output cadences, measure the mass and light distribution of a galaxy, and inspect the progenitors behind a measurement.

## Acceptance criteria

- [x] Align recorded StudyTable timelines by nearest redshift using explicit snapshot maps. Retain actual redshifts, signed differences, repeats, masked gaps, units and receipts. An optional absolute tolerance limits matches.
- [x] Measure the physical 3D inertia tensor in the selected frame and recover ordered principal moments and orthonormal axes.
- [x] Bound ordered Study batches by both rows and selected particle counts. Handle an oversized object alone and plan without loading particles.
- [x] Compute masked Gini and M20 with explicit flux and surface brightness conventions, including uneven pixels and ties.
- [x] Lay out a SubLink subtree by leaf counts and draw recorded links at actual snapshots, preserving skips and the main branch.

## Decision

Keep alignment in the detached StudyTable view from [ADR-027](../../adr/0027-study-timeline-and-batches.md). Use each simulation's own snapshot metadata at comparison time. Matching leaves definitions, cache identities and portable table schemas intact. Use the same validated input descriptions for batch sizing and freezing. No new dependency or cross-layer import is needed.

## Outcome

[PR #66](https://github.com/wx-ys/pynbody-extras/pull/66) merged on 2026-12-16 (`1eb3682`). [Verification](handoff.md)

The [four-particle example](../../../examples/compare_galaxies.py) creates two independent simulations. It measures the inertia and principal frame in a shared Pipeline scope, checks the frame restoration, measures a two-source image and plots each merger tree. The [comparison guide](../../database.md#compare-two-histories-by-redshift) explains how to read offsets and masked cells. The [measurement guide](../../particle_recipes.md#galaxy-structure-and-evolution) covers units, degeneracy and pixel conventions.

Use the particle budget to limit work per batch. A root loader can still allocate the whole snapshot. The two simulations in the example are synthetic. The real cutout comparison remains in [TASK-0006](../TASK-0006/en.md).
