# Particle input and data products

[中文](README.zh-CN.md) · [Package map](../README.md) · [Maintenance](AGENTS.md) · [Measurement index](../properties/README.md)

Import readers and writers directly or through the public measurement index. Opening a product uses its data and metadata without constructing the calculator that produced it.

| Data | Module |
| --- | --- |
| Live simulation particles | [Snapshot readers and gas fields](../snapshots/README.md) |
| Split cosmological snapshots | [AREPO headers and particle columns](arepo.py) |
| Selected HDF5 columns | [Particle chunks](particle_chunks.py) |
| Equilibrium ions and cooling grids | [Table binding and evaluation](ionization.py) · [Published formats](_equilibrium_files.py) |
| A scalar grid or cube | [HDF5 regions, reductions and FITS output](grid.py) |
| Aligned fields, masks and sky coordinates | [Field collections](field_products.py) |
| Position-position-velocity cubes | [PPV export](ppv.py) |

Use a new destination path. In this example the first dimension is x and the second is y. Cropping keeps the original coordinates.

```python
from pynbody.array import SimArray
from pynbodyext.products.grid import read_product, write_product

grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]), "T": SimArray([[1.0, 3.0]], "K")}
write_product(grid, "temperature.h5", field="T")
cut = read_product("temperature.h5", region=(slice(None), slice(1, 2)))
assert cut["values"].tolist() == [[3.0]]
```
