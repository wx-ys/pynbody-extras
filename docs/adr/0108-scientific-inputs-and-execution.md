# ADR-108 · Physical inputs and execution evidence

[FEAT-0099](../work/FEAT-0099/en.md) · Reviewed target architecture, first implementation group

## Decision

A scientific method declares its required inputs and output dimensions before evaluation. Separate mass flux and volume flux at both array and graph entry points. Bind exact roles on the existing pipeline and verify actual values before numerical work. Leave collection of independent failures to the existing execution engine. An upstream null is never evidence of an intentional omission. The old ambiguous recipe cannot stand in for either new definition.

Use one structural decoder for the logical root and its view suffix. The identity provider owns the observed particle range. A named loader describes how to load data, and the ordered selection distinguishes the root's particle space from a complete file and from a view inside that space. Require matching evidence at reload. Unknown partial ranges are session-only. An index digest supports comparison, not reconstruction. Full files retain their existing keys. Keep reads of existing pinned evidence independent of eligibility for a new cache hit.

Keep physical particle types distinct from access families and explicit scientific cuts. A column supplied by the simulation and an estimate obtained from other columns retain their own meaning.

The numerical owner resolves each potential component when preparing the evaluator. Validate explicit requirements against that prepared evaluator. Record its implementation separately from the request. A callback can own an external implementation and a track can supply previously computed data. Neither proves which accelerated kernels ran. A resource ceiling cannot change the receiver geometry of an FMM walk or the grouping used for adaptive orbit error control.

## Consequences

Use the existing DAG, typed addresses, result validation and fixed receipts. Do not infer intent from missing values, size alone or a backend label. Allow incompatible definitions before release. Do not rename, upgrade or rewrite scientific results in place. No alternative scheduler or persistence layer is introduced.
