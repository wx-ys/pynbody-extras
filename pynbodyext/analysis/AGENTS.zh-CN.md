# 维护分析函数

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [分析导航](README.zh-CN.md)

- 将函数和对应的结果记录放在一起。导入分析模块时避免加载具体计算器。若确实依赖上游计算器，只在所需的执行分支中解析，见[轨道环境测量](catalogues/environment.py)。
- 通过[数值算法](../kernels/)共享计算。将[星表列校验](../kernels/catalogue.py)和[分箱及稳定分组](../calculate/bins/_adapters/catalogue.py)分开处理。保留单位、标识符、缺失时刻和输入顺序。
- 检查[星表列](../../tests/test_catalogue_columns.py)、[粒子轨迹](../../tests/test_particle_trajectories.py)和[导入边界](../../tests/test_property_domains.py)。修改选定的公开名称时遵循[测量指引](../properties/AGENTS.zh-CN.md)。
