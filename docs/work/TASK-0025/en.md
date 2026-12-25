# TASK-0025 · Separate core frameworks, shared algorithms and product interfaces

[简体中文](zh-CN.md) · [ADR-067](../../adr/0067-framework-boundaries.md) · [Handoff](handoff.md)

The maintainer approved option B after reviewing the audit of 9a64537. Injected failures exposed registered readers after failed imports. Counting bins, cameras, database summaries and product I/O loaded unrelated implementations. Separate by responsibility without classifying scientific domains.

## Acceptance criteria

- [x] P0. Guard failed registration and retries. Preserve explicit overrides and normal restoration.
- [x] P1. Load value readers, basic counts, SPH and stored profile identifiers independently.
- [x] P2. Separate I/O and analysis from concrete calculators. Defer visualization and database summaries.
- [x] P3. Load core exports on demand and isolate trusted assembly declarations from execution.
- [x] P4. Extract host-independent numerical routines without changing scientific definitions.
- [x] P5. Consolidate shared code and remove historical import redirects, record aliases and documentation fallbacks. Verify current entry points, recipes and the complete suite.

## Where to make changes

| Responsibility | Source |
| --- | --- |
| Built-in operation and reader ownership | [Trusted declarations](../../../pynbodyext/_wiring.py) and [activation](../../../pynbodyext/_assembly.py) |
| Bin membership, cached columns, field and SPH adapters | [Bin framework](../../../pynbodyext/calculate/bins/AGENTS.md) |
| Six automatically discovered host families and explicitly imported calculators | [Extensions](../../../pynbodyext/extensions/README.md) |
| Array calculations shared by different hosts | [Kernels](../../../pynbodyext/kernels/README.md) |
| Catalogue, history and detached analysis | [Analysis](../../../pynbodyext/analysis/README.md) |
| File layout, format validation and I/O | [Products](../../../pynbodyext/products/README.md) |
| Curated measurement exports | [Public index](../../../pynbodyext/properties/README.md) |

A new host operation lives in one public module in the appropriate directory. Its host discovers it on first use. Refresh generated files for release documentation and typing. Independent calculators use explicit imports. No scientific-domain taxonomy is required.

## Breaking changes

Use the public package index or import from the definition site. Class names for the six core recipes now start with `pynbodyext.calculate.`. Recreate recipes from trusted definitions. The loaders no longer restore the old names, v1 calculator and sample envelopes, or old pickle layouts. Open pinned results by their saved references. No database or file conversion is performed. Use `get_statistic(name)` to resolve and call a raw reduction. Select the compact log format by name.

All six phases were verified on Windows CPython 3.11. The full suite passed 7,513 tests. The installed wheel passed 161 tests. See [PR #144](https://github.com/wx-ys/pynbody-extras/pull/144) and the [verification log](handoff.md).
