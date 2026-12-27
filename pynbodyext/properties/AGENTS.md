# Maintaining scientific measurements

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guidelines](../AGENTS.md) · [Measurement index](README.md) · [Bin migration guide](../calculate/bins/MIGRATION.md)

## Where to edit

This package exposes a curated namespace. Edit the defining modules listed in the [measurement index](README.md). Follow the [extension guide](../extensions/AGENTS.md) and [ADR-067](../../docs/adr/0067-framework-boundaries.md) for ownership and import boundaries.

| Work | Implementation |
| --- | --- |
| Read a particle selection | [Particle measurements](../extensions/properties/), e.g. [gas flows](../extensions/properties/flows.py) |
| Process one upstream value | [Postprocessors](../extensions/postprocessors/), e.g. [mass loading](../extensions/postprocessors/flows.py) |
| Reuse a calculation across measurements | [Numerical kernels](../kernels/) or [shared helpers](../extensions/_shared/), e.g. [axes](../extensions/properties/_axes.py), [gas](../extensions/properties/_gas.py), [coordinates](../kernels/neighbourhood.py) |
| Match catalogue rows or follow particles through time | [Analysis guide](../analysis/AGENTS.md), [matching](../analysis/catalogues/matching.py) and [trajectories](../analysis/histories/trajectories.py) |
| Read or write data products | [Product guide](../products/AGENTS.md), [grids](../products/grid.py) and [field blocks](../products/_field_blocks.py) |

- Implement `PropertyBase.calculate(sim, params)` for particle data. Preserve [selection](../filters/README.md) and [reference frame](../transforms/README.md). Document units, empty inputs and zero denominators.
- Implement `PostprocessorBase.process(value)` with `source=` for one upstream result. See [ADR-014](../../docs/adr/0014-dag-value-postprocessors.md). For a named operation on a host value, check the [bin and Post interfaces](../calculate/bins/README.md).
- Import a new standalone calculator directly from its implementation module. Importing that module registers its explicit `signature_name`. Keep shared code free of provider imports. Use [column helpers](../kernels/catalogue.py) for row alignment and cuts and [bin helpers](../kernels/catalogue_groups.py) for stable groups. Copy borrowed input before writing and retain each column's conversion context.

## Public names and checks

For a curated alias, import the name once under `TYPE_CHECKING` in [the public namespace](__init__.py). Routes supply `__all__` and both measurement index name columns. Add a localized topic row only for a new owner module. Keep implementation paths accurate. Review `signature_version` when physical meaning changes. Check [defining modules](../../tests/test_property_domains.py), [calculator identities](../../tests/test_measurement_owners.py) and [runtime annotations](../../tests/test_galaxy_runtime_hints.py).

Exercise [empty selections](../../tests/test_properties.py), [rotation and units](../../tests/test_inertia.py) or [shell boundaries and flux signs](../../tests/test_radial_mass_flux.py) as appropriate. Refresh the [trusted replay routes](../../scripts/refresh_routes.py) after changing shipped signatures or imports. Follow the [disclosure protocol](../../docs/agent/docstrings.md) and [refresh the catalogue](../../scripts/refresh_disclosure.py) before release. Keep both measurement indexes in sync.
