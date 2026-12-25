# Maintaining scientific measurements

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guidelines](../AGENTS.md) · [Measurement index](README.md) · [Bin migration guide](../calculate/bins/MIGRATION.md)

## Where to edit

This package keeps the historical imports, catalogue and history functions, records and data exchange tools. Follow the [extension guide](../extensions/AGENTS.md) and [ADR-066](../../docs/adr/0066-explicit-calculators.md) for new calculators.

| Work | Implementation |
| --- | --- |
| Read a particle selection | [Particle measurements](../extensions/properties/), e.g. [gas flows](../extensions/properties/flows.py) |
| Process one upstream value | [Postprocessors](../extensions/postprocessors/), e.g. [mass loading](../extensions/postprocessors/flows.py) |
| Reuse a calculation across measurements | [Shared numerical helpers](../extensions/_shared/), e.g. [axes](../extensions/_shared/axes.py), [gas](../extensions/_shared/gas.py), [coordinates](../extensions/_shared/neighbourhood.py) |
| Match catalogue rows or follow particles through time | [Matching](catalogues/matching.py) and [trajectories](histories/trajectories.py) |
| Read or write data products | [Grid products](products.py) and [field blocks](_field_blocks.py) |

- Implement `PropertyBase.calculate(sim, params)` for particle data. Preserve [selection](../filters/README.md) and [reference frame](../transforms/README.md). Document units, empty inputs and zero denominators.
- Implement `PostprocessorBase.process(value)` with `source=` for one upstream result. See [ADR-014](../../docs/adr/0014-dag-value-postprocessors.md). For a named operation on a host value, check the [bin and Post interfaces](../calculate/bins/README.md).
- Import a new standalone calculator directly from its implementation module. Importing that module registers its explicit `signature_name`. Keep shared code free of provider imports. Use [catalogue helpers](../extensions/_shared/catalogue.py) for row alignment, cuts and stable groups. Copy borrowed input before writing and retain each column's conversion context.

## Compatibility and checks

Preserve existing names in [the public package](__init__.py), old module paths and corresponding `.pyi` exports. Review `signature_version` when physical meaning changes. Preserve persistent identities such as [DehnenResult](../extensions/properties/bar_pattern_speed.py). Check [module aliases](../../tests/test_property_domains.py), [calculator identities](../../tests/test_measurement_owners.py) and [runtime annotations](../../tests/test_galaxy_runtime_hints.py).

Exercise [empty selections](../../tests/test_properties.py), [rotation and units](../../tests/test_inertia.py) or [shell boundaries and flux signs](../../tests/test_radial_mass_flux.py) as appropriate. Refresh the [trusted replay routes](../../scripts/refresh_routes.py) after changing shipped signatures or imports. Follow the [disclosure protocol](../../docs/agent/docstrings.md) and [refresh the catalogue](../../scripts/refresh_disclosure.py) before release. Keep both measurement indexes in sync.
