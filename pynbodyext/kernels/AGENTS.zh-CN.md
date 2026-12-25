# 维护数值算法

[English](AGENTS.md) · [上级指南](../AGENTS.zh-CN.md) · [模块索引](README.zh-CN.md) · [ADR-067](../../docs/adr/0067-framework-boundaries.zh-CN.md)

1. 使用显式数值输入。避免导入计算框架、扩展、成像、数据产品、可视化或存储模块。
   通用的单位和粒子检查优先使用[工具层](../util/AGENTS.zh-CN.md)。
2. 粒子归属、坐标轴、查询缓存和已存列转换由[分箱框架](../calculate/bins/AGENTS.zh-CN.md)
   负责。计算器配置、注册与配方构建交给[宿主或扩展](../extensions/AGENTS.zh-CN.md)。
3. 分别测试共享算法、实时测量和已存数据分析。检查单位、空选择、掩码、边界归属和舍入。
   运行[数值算法测试](../../tests/test_numerical_kernels.py)和
   [依赖检查](../../tests/test_package_layers_contract.py)。
