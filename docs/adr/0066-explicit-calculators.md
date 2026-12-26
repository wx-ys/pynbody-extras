# ADR-066 · Host operations and explicit calculators

[简体中文](0066-explicit-calculators.zh-CN.md) · [TASK-0024](../work/TASK-0024/en.md) · [ADR-065](0065-host-extensions.md)

> **Compatibility update.** [ADR-067](0067-framework-boundaries.md) and [ADR-068](0068-scientific-inputs.md) supersede the requirements below to keep legacy module aliases and readers. Use the [package map](../../pynbodyext/README.md) for current imports and extensions.

The maintainer reviewed the cold-import audit of bc1a0cb and authorized P0–P8. This changes ADR-065 for independent calculators. A public file in one of six host directories is discovered on the first corresponding name lookup. A standalone particle measurement or single-source calculator is explicitly imported. Its module registers only its declared portable types through the existing class hook. Adding a class no longer changes the top-level properties API by scanning at runtime. A missing attribute, dir() and a simple graph must not import every measurement.

Keep historical exports as lazy aliases. Resolve missing shipped calculator types for portable replay from a generated, trusted table, validate the entire payload and preserve old keys. Never import a path supplied by a portable recipe. External code must be explicitly imported. Preserve the class identities of measurement records and old Python imports. Resolve structural adapters by fixed operation ID separately from scientific discovery. Expanding a lookup must not expose a half-initialized registry.

Host-specific data contracts and adapters may share immutable settings, declared data and numerical routines. Keep concrete scientific implementations outside the framework. Legacy validation must still reject incompatible source selections, units or frames. Retain raw access where a measurement genuinely needs the particle source. Enforce ownership and dependency direction through tests including cold processes and independent saved-data calculations.

Release checks own the complete inventory, static shortcuts and compatibility tables. They may inspect all providers in isolation. Runtime calls do not consult the offline guide. No domain classification, additional dependency or hot reload.
