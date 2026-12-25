# ADR-067 · Framework boundaries and current entry points

[简体中文](0067-framework-boundaries.zh-CN.md) · [TASK-0025](../work/TASK-0025/en.md)

The maintainer reviewed and approved option B, P0–P5. This decision supersedes the migration requirements in ADRs 061, 065 and 066 for retaining relocated modules, pickle identities and retired catalogue bookmarks. Remove compatibility-only redirects, historical module attributes and dedicated legacy resolution. Replace assertions about obsolete paths with ownership, absent path, current signature and fresh-process reconstruction tests. Old scripts, recipes and serialized records may require rewriting or remeasurement. Never rewrite user data automatically.

Keep the current curated top-level APIs, scientific operations, custom extensions, first-use discovery for six host families and explicit calculator imports. Names describe the current interface without falsifying Python definition sites. Preserve units, boundaries, selections, statistics, versions and read/write safeguards. Active scientific options and pinned observations are distinct from migration support.

Bins owns membership, caching and adapters. Numeric kernels stay independent of graphs, extensions and data services. Analysis and product modules work on measured values or independent I/O. Trusted routes come from package declarations. Arbitrary stored paths cannot initiate imports. A failed registration cannot restore data via a residual callback. Retain family discovery without per-name scanning or domain classification.

Use the current calculator signature and SampleTable v2 schemas. Reject retired v1 envelopes, old Pipeline pickle layouts and the six removed core calculator paths. Preserve access to already pinned data independently of reconstruction. Keep custom declarations and the scientific file readers used by current writers.

Drop explicit signature aliases for superseded classes, the two compatibility wrappers for raw statistic lookup and evaluation, and the historical compact log format variables. Use a unique signature_name per registered calculator, get_statistic for raw reductions and the current log format selector.
