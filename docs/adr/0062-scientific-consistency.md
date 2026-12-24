# ADR-062 · Consistent scientific inputs and results

[简体中文](0062-scientific-consistency.zh-CN.md) · [TASK-0020](../work/TASK-0020/en.md)

## Decision

Keep the execution, import and persistence layers of ADR-032 and ADR-061. Use the existing node parameter snapshots to detect drift before the engine or Database can reuse a result. Walk shared dependencies once per validation. A changed signed field requires a new calculator. Opaque inputs remain eligible for local execution under the existing session rules. Completed results keep their captured signatures even if their original calculator changes later.

Use the effective identity of a partial input before a store lookup. A path cannot identify a partial root. Preserve explicit logical revisions with dedicated loaders. Preserve the current-pointer and pinned-version formats. Recompute suspected old collisions from the original data.

Keep unit conversion at the point where field and context are available. Enforce explicit bounds in coordinate units, and keep masked data distinct from execution status. Share numerical implementations where the definition is the same. Preserve the legacy shifted percentile and standalone transform lifetime. Teach the discrete inverse CDF and managed Pipeline scope explicitly. Extend discovery without making the reader execute code or load scientific dependencies.

## Compatibility

Use the same snapshot revision for a sample row, its receipts and the selection record. A partial file load gets a process-local lifetime token unless a dedicated logical loader identifies it. In-place edits to snapshot arrays still require a refresh. The snapshot address alone cannot describe those edits.

Use signature version 1 for `SurfaceDensity`, `KappaRot`, `KappaRotMean` and `Sightline`. This separates corrected unit scales and endpoint calculations from existing records. Distinguish `ParamContain(method="inverted_cdf")` by its method argument. Keep the existing key for the default legacy definition. Preserve the existing array size threshold for ordinary data. Numeric boundaries that define an axis must remain reconstructible across that threshold.

Keep particle field conversion and finite SPH chord integration in shared utilities. Radial membership stays with bin measurements. Single rays retain their particle order and the camera retains its candidate search and batching. The image adapter resolves explicit keys consistently while preserving separate scientific and display products.

Review changes to stored numerical meanings with versioned signatures. Do not rewrite prior receipts, reinterpret old estimators, or make large particle arrays implicit recipe data. Run focused counterexamples and the full suite before merge.
