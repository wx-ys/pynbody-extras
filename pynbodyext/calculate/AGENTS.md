# Maintaining calculators

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guide](../AGENTS.md) · [Contracts](REFERENCE.md) · [Runtime](runtime/AGENTS.md) · [Result stores](store/AGENTS.md) · [Bins](bins/AGENTS.md) · [Adding scientific providers](../extensions/AGENTS.md)

The [layering tests](../../tests/test_layering_contract.py) allow runtime imports within the same layer or to its left. Imports inside functions count too.

```text
interfaces ← display ← params ← diagnostics ← result ← store ← runtime ← nodes ← bins ← sample ← study ← __init__
```

- If a lower layer needs to recognize a node or call a constructor in a higher layer, declare a protocol or registration hook in [interfaces.py](interfaces.py). Supply the implementation in the higher layer. Calculators must run without SQLAlchemy.
- Declare dynamic parameters in [params/fields.py](params/fields.py). Reuse [RuntimeCalculatorBase](nodes/runtime_base.py) for parameter preparation and execution. Add domain measurements to the relevant scientific package.
- When adding a node kind, check [serialization and reconstruction](nodes/serde.py), [signatures](result/signature.py) and [text rendering](result/render.py). Run the [signature round trips](../../tests/test_signature_roundtrip.py) and [calculator contracts](../../tests/test_calculate_contract.py). Verify full hashes for existing recipes.

## Host boundaries

Follow [ADR-066](../../docs/adr/0066-explicit-calculators.md) and the [extension guide](../extensions/AGENTS.md).
Keep the ordinary [Post protocol](nodes/post.py) usable before any bin host is imported.
Resolve structural conversions by their existing operation IDs through [assembly](../_assembly.py).
Scientific lookups select one host. Use `Post.for_family("field")` for fields and reserve
`Post.qualified()` for a complete inventory. Import independent particle and single-source
calculators explicitly. Check [cold imports and replay](../../tests/test_post_host_boundaries.py)
in a fresh process with a broken sibling provider.

## Names and replay

Check public names in [`__init__.py`](__init__.py). Keep display labels separate from `signature_name`.
When renaming a class, check its explicit persistent name and [recipe validation](nodes/recipes.py).
Bump `signature_version` if the same parameters now produce a different measurement.

For frozen objects, detached tables and pinned receipts see the [Study boundary](study/AGENTS.md).
