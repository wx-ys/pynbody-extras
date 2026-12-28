# Maintaining snapshot extensions

[简体中文](AGENTS.zh-CN.md) · [Owner map](../AGENTS.md) · [Fields](README.md) · [Decision](../../docs/adr/0080-snapshot-boundary.md)

- Start with the installed pynbody reader, family map, name mapper and unit attributes. Keep overrides in [_loader.py](_loader.py), whole-file validation in [arepo.py](arepo.py) and column conventions in [_arepo_schema.py](_arepo_schema.py). Keep bounded output in [products](../products/AGENTS.md).
- Register parameter-free gas fields only on [GasFieldSnap](derived.py). Share the [numeric kernel](../kernels/thermochemistry.py) and [particle input checks](../util/_particle_fields.py) with calculators. Keep the import direction toward kernels and utilities.
- Run [native reads](../../tests/test_arepo_snapshot.py), [bounded reads](../../tests/test_arepo.py), [cache isolation](../../tests/test_particle_cache_gadget.py) and [field order](../../tests/test_snapshot_fields.py). Recheck native dispatch, delayed promotion on failure, unit conversion, exact IDs, family collisions and named replay on a pynbody upgrade.
- On a pynbody or h5py upgrade, run [repeated partial opens](../../benchmarks/README.md) and check the default unit cache across epochs. Keep scale factors on the snapshot.
