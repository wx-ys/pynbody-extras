# 粒子输入与数据产品

[English](README.md) · [包导航](../README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md) · [测量索引](../properties/README.zh-CN.md)

可以直接导入读写函数，也可以使用测量索引里的公开入口。读取产品只需文件中的数据和元数据，无需构造生成它的计算器。

| 数据 | 模块 |
| --- | --- |
| 快照中的粒子 | [快照读取与气体字段](../snapshots/README.zh-CN.md) |
| 多文件宇宙学快照 | [AREPO 文件头与粒子列](arepo.py) |
| 选定的 HDF5 列 | [粒子分块](particle_chunks.py) |
| 平衡离子与冷却表 | [表格绑定与求值](ionization.py) · [已发表格式](_equilibrium_files.py) |
| 单个标量网格或数据立方 | [HDF5 区域、归约和 FITS 输出](grid.py) |
| 对齐的字段、掩码和天球坐标 | [字段集合](field_products.py) |
| 位置–位置–速度数据立方 | [PPV 导出](ppv.py) |

请使用新的输出路径。本例第一维为 x，第二维为 y。裁剪后保留原始坐标。

```python
from pynbody.array import SimArray
from pynbodyext.products.grid import read_product, write_product

grid = {"axes": ("x", "y"), "edges": ([0, 1], [0, 1, 2]), "T": SimArray([[1.0, 3.0]], "K")}
write_product(grid, "temperature.h5", field="T")
cut = read_product("temperature.h5", region=(slice(None), slice(1, 2)))
assert cut["values"].tolist() == [[3.0]]
```
