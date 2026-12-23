# Maintaining scientific measurements

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guidelines](../AGENTS.md) · [Measurement index](README.md) · [Bin migration guide](../calculate/bins/MIGRATION.md)

## Where a measurement belongs

- For a particle measurement implement `PropertyBase.calculate(sim, params)`. Use [filters](../filters/README.md) and [transformations](../transforms/README.md) to make selection and frame explicit. Document physical units, empty inputs and zero denominators.
- For one upstream result use `PostprocessorBase.process(value)` with `source=` per [ADR-014](../../docs/adr/0014-dag-value-postprocessors.md). Check [bin queries](../calculate/bins/README.md) before duplicating an existing profile or image operation.
- Group related calculations by the physical quantity. [`_gas.py`](_gas.py) shares units and shell definitions. [`_neighbourhood.py`](_neighbourhood.py) shares coordinate and minimum-image handling.
- Use [`_catalogue.py`](_catalogue.py) for aligned columns, row selection and stable bin groups. Keep it independent of individual measurements. Treat numeric inputs as borrowed and copy before writing. Use the column's conversion context for cuts and keep the measurement's missing-value policy explicit. Check [catalogue tests](../../tests/test_catalogue_columns.py).

## Public names and checks

Export calculators in [`__init__.py`](__init__.py). Keep `signature_name`
importable at the public path and review `signature_version` if the physical
meaning of a recipe changes. Check [signature identity](../../tests/test_signature_type_identity.py)
and [runtime annotations](../../tests/test_galaxy_runtime_hints.py).

Exercise [empty inputs](../../tests/test_properties.py), [precision, rotation and units](../../tests/test_inertia.py)
or [shell boundaries, velocity cuts and flux signs](../../tests/test_radial_mass_flux.py)
as appropriate. For an automatic scientific route use the [Discovery section](../../docs/agent/docstrings.md)
and run `uv run --no-sync python scripts/refresh_disclosure.py`. A module without
`__all__` can opt in at its own import path. Keep manually curated bilingual
measurement tables paired when editing them.
