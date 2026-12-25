# 维护数据产品读写

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [产品导航](README.zh-CN.md)

- 文件读写函数应独立于具体的粒子测量和后处理器。仅在处理相应文件格式时导入所需依赖。共用[网格布局检查](_layout.py)和[粒子分块校验](_chunks.py)。
- 保留坐标轴顺序、网格边界、物理单位和转换上下文。遵守各格式的文件创建保护。流式写入 HDF5 网格时，只有在所有块通过校验后才可标记完成。读取时必须拒绝未完成的产品。
- 测试[网格读写](../../tests/test_products.py)、[字段集合](../../tests/test_field_products.py)、[分块输入](../../tests/test_particle_chunks.py)和[写入中断](../../tests/test_viz_grid_io.py)。检查[独立导入](../../tests/test_independent_calculators.py)，公开名称遵循[测量指引](../properties/AGENTS.zh-CN.md)。
