# Why the project used two distributions

[Current installation](../../README.md#installation) · [Upgrade steps](../adr/0105-single-distribution.md#upgrade-from-a-split-installation)

In November 2026, SPIKE-0001 explored how to include the ORM by default while
allowing a smaller calculation-only installation. Extras can add dependencies
but cannot remove a required dependency. [ADR-019](../adr/0019-full-core-distribution-ownership.md)
therefore assigned the import tree, native extension and resources to a core
distribution. A metadata-only distribution pinned that core version and added
SQLAlchemy. This kept each installed file under one owner.

[ADR-105](../adr/0105-single-distribution.md) retires the split. Storage and imaging
now ship with the root project. The Python import remains `pynbodyext`.

The [original proposal and experiment](https://github.com/wx-ys/pynbody-extras/blob/d9a824ace1c4143da522652454a3c18f8ed32f3a/docs/design/packaging-decision.md)
and [installation evidence](installation-matrix.md) document the earlier design.
