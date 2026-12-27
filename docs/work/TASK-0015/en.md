# TASK-0015 · Simplify analysis APIs and reduce coupling across the package

[简体中文](zh-CN.md) · [Issue #112](https://github.com/wx-ys/pynbody-extras/issues/112) · [Evidence](handoff.md)

## Scope

Review the package after [TASK-0014](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0014/en.md). Compare the entry points for building a measurement, reading its result, analysing a study and displaying an observation. Preserve existing scientific definitions, public imports, signature identities, file formats, optional dependencies and the single evaluation engine.

## Acceptance

- [x] Inspect the package dependency graph and public entry points. Remove avoidable deferred dependencies. Keep the startup graph acyclic and tighten the inventory when an edge disappears.
- [x] Make result traversal handle deep graphs and shared dependencies. Read observations from the grouped node state when the index is missing. Keep existing result and report APIs.
- [x] Use one definition of constructor arguments for live labels, stored recipes and parameter tables. Preserve rendered text, keyword-only defaults, factory semantics and full signature hashes.
- [x] Share catalogue validation and grouping below the scientific measurements. Preserve missing values, units, row order and seeded draws.
- [x] Reuse study metadata within each operation and avoid decoding signatures just to enumerate labels. Preserve independent public signature objects, validation at trust boundaries and database snapshots.
- [x] Reuse camera geometry and observation assembly. Allow a rendered band to be selected consistently from a value or plan, keeping named scientific maps first.
- [x] Keep pending save receipts out of result counts and previews. Preserve confirmed reused versions and low-level records without summaries.

## Decisions and checks

Follow [ADR-029](../../adr/0029-implementation-ownership.md), [ADR-031](../../adr/0031-replay-and-display-boundaries.md) and [ADR-045](../../adr/0045-visualization-and-field-storage.md). Keep traversal, presentation, encoding, particle work and persistence in their existing layers. Share internal operations without adding public façades, global caches or an alternative executor. Submit calculation and import boundaries for human review.

Start with regressions and baseline comparisons. Run the import inventories, public API checks, focused tests, Makefile checks and unfiltered suite. Record the remaining trade-offs in the outcome.

## Outcome

[PR #113](https://github.com/wx-ys/pynbody-extras/pull/113) merged on 2026-12-23 (`eeecbcc`). [Verification](handoff.md)

- Reviewed 311 Python modules. The startup graph is acyclic. Extracting value encoding from signature containers and querying the supplied result removed both deferred cycles in `calculate.result`. Three groups remain. Node composition constructs related calculator types, database objects navigate memberships in both directions, and image methods construct new images. Changing class paths or adding registries solely to break these edges would complicate extensions. Keep the directed-edge tests.
- The default inspection path is [Result.find](../../../pynbodyext/calculate/README.md). It deduplicates shared dependencies. The path walk preserves repeated visits and rejects back edges. Missing observation indexes use the owning graph, including after a dataclass copy. Live labels read local plugin classes directly.
- Sixteen measurements share catalogue columns, unit checks, masks and stable grouping. The star-forming sequence assigns bins once. Study operations reuse decoded signatures internally. Reading a label needs no signature, and building a table still verifies its input independently.
- A failed save exposed an unconfirmed pointer in the result count and preview. Both now check exact receipts in the same read snapshot. The preview still shows up to 20 visible entries. A nonempty count normally needs two metadata queries. Pending versions require bounded extra reads.
- Camera geometry and observation assembly are shared by ordinary and tiled rendering. [viz.image](../../../pynbodyext/viz/README.md) accepts band names on observations and plans. A named scientific map wins in a collision. Measurements and storage schemas are unchanged.
- The largest remaining interfaces are `properties` and `calculate`. Keep their public names and guide readers through examples grouped by task. Keep the execution engine, native kernels, ORM transaction boundaries and plotting style decisions separate. These changes need human review of the calculation and import boundaries.
