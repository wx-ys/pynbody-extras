# Calculation, persistence and discovery

[中文](calculator-data-2026-12-12.zh-CN.md) · [Examples](../database.md) · [ADR-025](../adr/0025-readable-keys-and-bin-values.md) · [ADR-026](../adr/0026-particle-overlap-and-sublink.md) · [ADR-027](../adr/0027-study-timeline-and-batches.md)

> **Design review from 2026-12-12.** The proposals at the end reflect that revision.
> For implemented features see [particle ID matching](../../pynbodyext/util/README.md),
> [scientific providers](../../pynbodyext/extensions/README.md) and [observations](../../pynbodyext/viz/README.md).
> Check [replay and file support](../adr/0068-scientific-inputs.md) before opening old data.

## Responsibilities at the time of review

| Task | Interface | Scientific identity or evidence |
| --- | --- | --- |
| Exchange an algorithm | `calculator.signature_key`, `CalculatorBase.from_key` | Canonical parameters, registered type names and versions in CalculatorSignature |
| Select particles and a frame | `filter`, ordered `transform`, named Pipeline | Declared scope and observed uses |
| Locate input particles | Database, snapshots, catalogues, halos, subhalos, selections and members | Namespace, snapshot, catalogue revision, typed raw number or exact input identity |
| Find measured objects | `db.results.where(calculator=key)`, also `filter`, `transform`, `uses`, `context` | Output path, object locator and pinned reference |
| Inspect actual particle use | `hit.members`, `member.used_by` | Recorded origin, role and occurrence. Missing evidence means unknown |
| Inspect fields | `db.describe(ref)` | Per-version summary derived from the encoded axes, fields and units |
| Redraw a measurement | `db.fetch(ref).value`, `SavedBins` | Measured axes, values, units and subsets. The display chooses the colormap and limits |

DataObject and catalogue objects describe reloadable inputs. Recipe owns the calculation definition. ResultLink and pinned receipts connect these to results. RecipeOutput indexes declared outputs. ResultSummary holds derived metadata. An alias names a recipe on one input. Pin the version and output path for published figures.

## Caching and tracing

| Lifetime | Reuse | Inspection |
| --- | --- | --- |
| Execution | Shared dependencies in matching execution contexts | Compare `run(cache=False, perf_time=True, observe=True)`, `result.execution_tree` and `result.report_trace_tree()` |
| Live grid | Same grid, parent selection, statistic, weight, transforms or apply arguments | `grid.cache.report()`. A measure change invalidates dependent values. Rerun after particle mutation |
| Database | Typed simulation identity and full recipe hash | Explicit save in `manual`, current lookup in `auto`, new measurement in `refresh`. Check `from_store` and `store_ref` |
| Study | Frozen inputs, recipe, receipt and output path | `Study.plan()` identifies gaps. StudyTable preserves missing, failed and zero independently |

Ordered eager queries are part of the recipe. A lazy query after a transform reverts can see a different frame. Saving captures only currently materialized fields, including dependencies. Give custom apply queries distinct names. Collisions keep every value with suffixes such as `#2`. Raw callables and particle assignments stay out of the grid. Strict queries, SPH renders and subsets use separate groups. Compare axis meaning, actual edges, units, frames and selections before overlaying two versions.

## Storage and scale

- Query individual objects interactively. For a fixed sample declare fields ahead of time with `with_active` and use `db.study`. For large catalogues page through metadata and batch by snapshot. Left-join measurements to inventory to preserve gaps. Size batches for the values retained by StudyTable.
- Each grid stores one coordinate system per version, with edges for continuous axes or pairs of bounds for gaps. Each field retains dtype, shape, units and portable provenance. Versions remain independent. Rerun old recipes whose eager measurements were absent from the signature.
- Try level-1 zlib on numeric arrays of at least 1 KiB, keep gains of at least one eighth, then use the existing JSON transport. With 32 synthetic particles a 128 × 128 sparse count map including axes occupied 2,103 bytes versus 131,072 raw count bytes. A normal random float64 array of that shape stayed raw.
- Use immutable files and ExternalFileRef for large spectral cubes or SKIRT products. Include type, size and checksum. A descriptor cannot restore overwritten bytes. Verify local resolution on the receiving machine.

## Particle membership and temporal links

- A catalogue revision records the host. On one snapshot revision `sub.overlap(host)` computes intersection, both fractions and containment from exact indices. Unknown, empty and disjoint memberships have distinct meanings. No all-pairs table is required.
- `SubLinkTree.read` follows source links to descendants, progenitors and the main branch. `db.import_sublink` pins a version with its source, selected root and snapshot catalogue bindings. Use `db.tree(name, revision=...)` to reopen and find saved measurements. (SnapNum, SubfindID) locates a catalogue node. SubhaloID connects tree nodes.
- Select one subtree from a large catalogue. Insert nodes in batches in one transaction. Without `root` all supplied topology stays in memory. Merger counting needs complete progenitor information.

## Main branches and large samples

- `tree.study` passes the exact objects on a main branch to Study. The timeline retains all recorded points, the tree version and gap reasons. Ordinary definitions keep v1 and branch definitions use v2. Both share table export, units, references and error handling.
- `db.study_batches` pages a catalogue by primary key or consumes an iterable in batches. The first iteration freezes the calculation columns. Process each batch independently and release its values. Preflight reuses column and root checks. Live mutable snapshots remain isolated.
- The [optional particle cache](../database.md#reuse-one-snapshot-across-batches) can retain a root across serial batches. Each calculation gets independent fields on demand. Budget memory for the root, working field copies and one page of results.
- The [runnable example](../../examples/follow_branch.py) binds two snapshots and preserves the intermediate gap on export.

## Proposed extensions

1. Cross-snapshot particle matching needs stable particle IDs, family definitions and limited candidates. Record method, counts and both denominators separately from the SubLink branch.
2. Build extensions from PropertyBase, PostprocessorBase and Pipeline. Kinematic decomposition can return named unit arrays. Record projection, random seed, instrument and PSF for mock observations. Pin executable version, input checksums and configuration for external jobs. Reuse job replay and receipts.
3. Start MCP and web adapters with the same read-only queries over locators, definitions, summaries and paginated receipts. Fetch explicit versions and fields for display. Limit remote execution to authorized types, inputs and budgets. Authorize writes separately. Never accept client-specified module paths, arbitrary file paths, pickle or Python code as requests. A key grants no authority.
