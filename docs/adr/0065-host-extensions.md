# ADR-065 · Scientific providers by host

[简体中文](0065-host-extensions.zh-CN.md) · [TASK-0023](../work/TASK-0023/en.md)

> **Compatibility update.** [ADR-067](0067-framework-boundaries.md) and [ADR-068](0068-scientific-inputs.md) supersede the requirements below to keep legacy module aliases and readers. Use the [package map](../../pynbodyext/README.md) for current imports and extensions.

## Decision and review

The maintainer reviewed the options and selected family-level discovery (option B) for P0–P7. Retain the existing public facade, numerical definitions, signatures, registered type names and historical imports. This extends [ADR-033](0033-bin-measurements-and-posts.md) and [ADR-061](0061-scientific-source-layout.md). Scientific domains play no role in loading or recipe identity.

Keep the DAG and ordinary Post protocol below its specialized hosts. Keep axes, statistic syntax, membership and structural columns in bins. The scientific columns `vcirc` and `gas_fraction` retain version zero in their provider. Separate host-specific implementations by extension protocol. Bind through registered operations, declared columns and value adapters. Keep shared numerical helpers independent of providers. Isolate legacy paths needed for pickle, Measurement records, discovery and static typing. Never read a detached profile by querying a live snapshot.

Discover only direct, public Python modules in the package's fixed extension families. A fresh process sees added files without a hand-written import list. Use one activation per family and retain the host's own registration checks. Do not infer a post family from its short name. Do not import paths supplied by portable recipes. Load trusted built-ins before validation during reconstruction. Reading a key for metadata or reading the packaged disclosure catalogue must not activate scientific plugins.

## Consequences

Use an isolated process for registry checks. A module import can have side effects. A failed family must fail closed and report its source. Restart after editing providers. No hot reload, entry-point scan, extra dependency or new executor. The installed catalogue remains an offline snapshot. Update it and test both typing modes for a release.
