# Maintaining scientific measurements

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guidelines](../AGENTS.md) · [Measurement index](README.md) · [Bin migration guide](../calculate/bins/MIGRATION.md)

## Source map

| Work | Example |
| --- | --- |
| Catalogue selection, matching and neighbours | [catalogues/matching.py](catalogues/matching.py) |
| Tracks and time windows | [histories/trajectories.py](histories/trajectories.py) |
| Galaxy structure and dynamics | [structure/inertia.py](structure/inertia.py) |
| Gas physics and flows | [gas/flows.py](gas/flows.py) |
| Stellar abundances and photometry | [stellar/photometry.py](stellar/photometry.py) |
| Projected observables and spectra | [observing/ppv.py](observing/ppv.py) |
| Grids, clumps and ray traversal | [spatial/grid_rays.py](spatial/grid_rays.py) |

Add new calculator implementations in [extensions](../extensions/AGENTS.md).
Use a public Python file directly inside `extensions/properties/` for particle
measurements or `extensions/postprocessors/` for reductions of a single upstream
value. Keep shared numerical functions in lower modules. Import their owning
modules directly, avoiding dependencies between implementations.

The table above locates existing modules and compatibility imports. In this tree,
[_axes.py](_axes.py) defines stellar axis conventions and
[_field_blocks.py](_field_blocks.py) handles field block serialization.
Keep classes with persistent record keys such as [DehnenResult](bar_pattern_speed.py)
at their original locations.

The flat `.pyi` files provide static types for existing imports. Follow a module's
re-exports to the code that defines each class. When extending a relocated module, keep its
stub exports in sync. New modules need no legacy alias or stub. Check the
[domain tests](../../tests/test_property_domains.py) and [ADR-061](../../docs/adr/0061-scientific-source-layout.md).

## Where a measurement belongs

- For a particle measurement implement `PropertyBase.calculate(sim, params)`. Use [filters](../filters/README.md) and [transformations](../transforms/README.md) to make selection and frame explicit. Document physical units, empty inputs and zero denominators.
- For one upstream result use `PostprocessorBase.process(value)` with `source=` per [ADR-014](../../docs/adr/0014-dag-value-postprocessors.md). Check [bin queries](../calculate/bins/README.md) before duplicating an existing profile or image operation.
- For existing measurements, [`_gas.py`](_gas.py) shares units and shell definitions. [`_neighbourhood.py`](_neighbourhood.py) shares coordinate and minimum-image handling.
- Use [`_catalogue.py`](_catalogue.py) for aligned columns, row selection and stable bin groups. Keep it independent of individual measurements. Treat numeric inputs as borrowed and copy before writing. Use the column's conversion context for cuts and keep the measurement's missing-value policy explicit. Check [catalogue tests](../../tests/test_catalogue_columns.py).

## Public names and checks

[`__init__.py`](__init__.py) preserves historical exports. New public calculator
classes are discovered on name lookup. Check [extension tests](../../tests/test_property_providers.py).
When moving a calculator, keep its existing `signature_name` and public import
path. Review `signature_version` if the physical
meaning of a recipe changes. Check [signature identity](../../tests/test_signature_type_identity.py)
and [runtime annotations](../../tests/test_galaxy_runtime_hints.py).

Exercise [empty inputs](../../tests/test_properties.py), [precision, rotation and units](../../tests/test_inertia.py)
or [shell boundaries, velocity cuts and flux signs](../../tests/test_radial_mass_flux.py)
as appropriate. For an automatic scientific route use the [Discovery section](../../docs/agent/docstrings.md)
and run `uv run --no-sync python scripts/refresh_disclosure.py`. A module without
`__all__` can opt in at its own import path. Keep manually curated bilingual
measurement tables paired when editing them.
