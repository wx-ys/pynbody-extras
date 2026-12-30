# 维护数值算法

[English](AGENTS.md) · [上级指南](../AGENTS.zh-CN.md) · [模块索引](README.zh-CN.md) · [ADR-067](../../docs/adr/0067-framework-boundaries.zh-CN.md)

1. 使用显式数值输入。避免导入计算框架、扩展、成像、数据产品、可视化或存储模块。
   通用的单位和粒子检查优先使用[工具层](../util/AGENTS.zh-CN.md)。
2. 粒子归属、坐标轴、查询缓存和已存列转换由[分箱框架](../calculate/bins/AGENTS.zh-CN.md)
   负责。计算器配置、注册与配方构建交给[宿主或扩展](../extensions/AGENTS.zh-CN.md)。
3. 分别测试共享算法、实时测量和已存数据分析。检查单位、空选择、掩码、边界归属和舍入。
   运行[数值算法测试](../../tests/test_numerical_kernels.py)和
   [依赖检查](../../tests/test_package_layers_contract.py)。

## 共享数组契约

- [星表列转换](catalogue.py)分别读取数据掩码和单位元数据。测量值用 `column_values`，阈值用 `cut_in_column`，换算到主列参考系的坐标用 `values_in_column`。输出仍需宇宙学换算时保留来源。粒子键使用 [integer_ids](../util/arrays.py)，防止大整数舍入。
- [minimum_image](neighbourhood.py) 接受与位移同单位的标量或逐轴周期长度。正好相差半个周期时，取最近的偶数镜像编号。该点是否可用由估计量决定。绕圈数与覆盖范围的限制在调用处明确处理。
- 立方盒中已知两个原始位置时用 [periodic_offset](neighbourhood.py)。它保留跨盒面近邻间隔的减法低位，区分真实半盒平局和舍入产生的平局。
- [网格数值核](grids.py)提供分块的 `grid_slices` 和 `real_fft_wavenumbers`。输入沿实际数组的轴序排列，波数按 x、y、z 返回。奇次导数在对应轴的 Nyquist 频率置零。

这些契约可用 `python -m pytest tests/test_numerical_kernels.py tests/test_catalogue_columns.py tests/test_filament_numerics.py` 验证。
