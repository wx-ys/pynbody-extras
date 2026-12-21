# Maintaining particle filters

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guidelines](../AGENTS.md) · [Usage](README.md)

- Define predicates with `FilterBase` in [filt.py](filt.py). Use `Param` to tie dynamic values to the appropriate fields and units. Export each public class in [`__init__.py`](__init__.py) so its `signature_name` resolves to that class.
- `FamilyFilter` returns a mask to the caller and carries the family internally through `FilterResult`. Only intersections preserve an unambiguous family constraint. Preserve parent order and duplicates. Reject global and family field collisions at read time as specified by [ADR-030](../../docs/adr/0030-filter-family-views.md).
- [Filter nodes](../calculate/nodes/filters.py) combine predicates and consume views. Check [dynamic apertures and observations](../../tests/test_selection_observations.py) and [signature replay](../../tests/test_signature_type_identity.py) when changing composition.
