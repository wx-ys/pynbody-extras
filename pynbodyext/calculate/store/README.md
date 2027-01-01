# Reusing results and retrieving earlier versions

[简体中文](README.zh-CN.md) · [Calculators](../README.md) · [Store contracts](REFERENCE.md) · [Maintenance](AGENTS.md)

Use `InMemoryResultStore` to reuse measurements in one process. All three calls use the same snapshot `sim`.

```python
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.properties import ParamSum

store = InMemoryResultStore()
calc = ParamSum("mass")
first = calc.run(sim, store=store)
assert calc.run(sim, store=store).from_store
latest = calc.run(sim, store=store, reuse=False)
assert latest.store_ref != first.store_ref
original = store.fetch(first.store_ref)
```

The input identity and full calculator signature hash identify a computation. Each save returns
a `RecordRef` pinned to one version. A refresh advances the current pointer. Earlier receipts still
retrieve their original results. Refresh after editing particles in place because the key stays the same.
Call `store.list_versions(first.store_ref)` to enumerate saved versions. Pinned references keep
working after deletion of the current pointer.

When calling `store.store(...)` directly, use the recipe and input from the run.
The store rejects failed or partial results and conflicting addresses before encoding.
A successful `None` is a value. A session input can be saved under an explicit stable
alias. You are responsible for that mapping. The saved provenance retains the original
session identity. When saving a retrieved result again, use its receipt's address.

For persistence across processes, import `SQLAlchemyResultStore` from [pynbodyext.sql](../../sql/README.md).
Use [Database](../../database/README.md) for object registration, result queries and recovery.
