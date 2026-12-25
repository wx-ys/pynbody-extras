# ADR-068 · Isolate scientific inputs and retire obsolete readers

[简体中文](0068-scientific-inputs.zh-CN.md) · [TASK-0026](../work/TASK-0026/en.md)

The maintainer reviewed the audit of a701147 and selected option B. This extends ADR-067 and supersedes requirements for historical readers and forwarders. Keep scientific definitions, units, selections, axes, masks, precision and weights. Discover six host families on first use and import independent calculators explicitly. Leave scientific domains unclassified.

Bin measurements consume read-only membership and geometry. Hosts own grouping, lazy reads, caches and registration. Numerical routines consume explicit values. Cross-family parameter conventions live under extensions/_shared. Each family owns its private helpers. Reading existing values and declaring plans should avoid activating unrelated calculations.

Retire the historical volume conversion, style and statistic aliases, dotted declarations, ambiguous short-name resolution, old object arrays and key tags, outdated table layouts and binary protocols. Keep valid user declarations, pinned observations, current scientific file formats, source-only fallbacks and both weighted quantile definitions. Fail explicitly. Never rewrite user data or import arbitrary names from a payload.

## Support boundaries

- A family publishes registrations only after all its providers succeed. Independent calculators still require an explicit import in every process that reconstructs their recipes. A producer can declare its deposition option with `method_parameter` so a saved result retains the method when read in a fresh process.
- A derived name must be an identifier. Dots belong to the query grammar. Use `Post.for_family()` to select a host. `Post.available()` qualifies ambiguous names. Use the three-dimensional field's `.volume` property. Retired report aliases and the `github` and `plain` styles no longer resolve.
- A portable dictionary needs unique reversible keys. Obsolete tags and ambiguous suffixed statistics fail. Different current queries can legitimately return the same column. Periodic clump catalogues require the resolved box size. Bound catalogues require the energy components.
- Opening an existing analysis database requires its current table set. Reading a confirmed result requires the complete recipe index for its declared outputs. New databases and complete standalone stores can still be initialized. Keep fixed references to earlier observations. Recompute unsupported records from inputs in a new database. There is no automatic data migration.
- Rebuild the optional native extension with the current sources. The PPV entry point takes columns via `ppv_broaden_columns`. The grid projection kernel accepts the current output arguments directly. Missing optional acceleration can use the numerical fallback. Support for the former binary calling conventions has ended.
- The two weighted estimators remain distinct. `p50` uses shifted interpolation, and `icdf50` uses the inverse empirical distribution. Removing the first estimator would alter the science.

## Verification

Use cold processes to check imports, registration rollback, recipe reconstruction and re-saving. Compare unit labels, shapes, dtypes, masks and array bytes with the same inputs on the parent revision. Rebuild and inspect the wheel so cached modules cannot reappear in a release.
