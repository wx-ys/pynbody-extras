# TASK-0021 · Unify scientific lookups, bin measures and numerical adapters

[简体中文](zh-CN.md) · [PR #140](https://github.com/wx-ys/pynbody-extras/pull/140) · [ADR-063](../../adr/0063-scientific-lookups.md) · [Verification](handoff.md)

## Reproduction

In 7513b1e a changed mass calculator could supply 10 solar masses for an x column whose correct sum was 18 kpc. Swapping the sample columns raised an error. A subgrid could expose widths in kpc and shell volumes in kpc cubed for the same measure. Per-bin application exposed masked values. A shared display scale dropped every large float32 value after unit conversion.

## Acceptance criteria

- [x] P0. Check live recipes before any reuse or binding. Historical keys stay readable. Register and execute the same snapshot revision in one ORM call. Reject unaddressed partial loads before a persistent write.
- [x] P1. Use one measure definition per effective grid scope. Keep independent child overrides, invalidate dependents once and preserve units, masks and conversion context through bin application and scientific imaging.
- [x] P2. Remove duplicate reads, repeated work in the same preparation phase, redundant graph traversal, panel assembly and report forwarding. Retain checks around user loaders and concurrent changes.
- [x] P3. Route shared particle functions through their owner and simplify bin state and query dispatch. Preserve public signatures, extension hooks, legacy imports, lazy dependencies and replay.

## Verification

Reproduce the audit counterexamples before each fix. Compare the full public exports and use both typing modes, the installed catalogue checks, the existing and new tests and the unfiltered Windows suite.

## Outcome

Live lookups now reject changed calculators before reuse. Explicit historical keys and receipts remain valid. The unit tests cover view ancestry, masked component values, overflow and changes to inherited measures on retained SPH views. A frozen Study column is planned once across input roots. Version reads, graph traversal and panel construction avoid duplicate work. All 1,438 export paths resolved, with no changes to the parameter names, kinds or defaults of 1,371 inspectable callable paths.

On Windows, 7,267 fast tests and 7,357 full tests passed. The full run included SQLite, a temporary PostgreSQL instance, native extensions and data-backed tests. See the [verification record](handoff.md) for the failing cases, independent numerical checks and limitations. Refresh any suspect historical result on its original input. No stored data was rewritten.
