# TASK-0027: Discover registered tools and publish a flat, typed API catalogue

## Context

Approved option B in ADR-069 at c735729. Domain routes duplicate provider declarations.

## Goal

Publish a typed, offline catalogue from the actual protocols and authored sections.

## Actual behavior

The v2 default returns five actions. Scripts own per-operation documentation.

## Expected behavior

Discover eligible classes and registered operations once. Keep import and execution authority separate.

## Reproduction

`disclose()["calculator/BinND"]` must be a short summary.

## Non-goals

No eager calculator imports, plugin scanning, changed numerical definitions or rewritten user data.

## Acceptance criteria

- [x] Flat listings, levels, aliases and geometry match the hosts.
- [x] Incomplete provider documents fail with locations. Examples run.
- [x] Rebuilt packages support offline discovery.

## Design notes

P0 baseline, P1 host snapshots, P2 collection and document migration, P3 typed reader, P4 retire topic routing. See [ADR-069](../../adr/0069-flat-disclosure.md).

## Test plan

Check extension failure isolation, inventory and signatures, numerical examples, both typing modes, full suite and installed wheel.

## Outcome

Schema 3 ships an English catalogue with 297 default selections and 71 hidden factory columns.
The 17 query constructors, 164 derived columns and 30 Posts use host declarations and local
documentation. Scientific tutorials remain independent of tool selection. The new reader replaces the
schema 2 action root directly. Existing clients should migrate to the
[selection and detail API](../../agent/disclosure.md).

Both installed variants returned the same listing. All 2,208 detail requests per variant and all
declared sections were readable with site packages disabled. The full suite passed on Windows.
See [handoff](handoff.md) for reproducible checks and verification limits.

## Open questions

None.
