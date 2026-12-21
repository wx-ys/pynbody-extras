# 维护图像操作

[English](AGENTS.md) · [绘图层约定](../AGENTS.zh-CN.md) · [插件示例](README.zh-CN.md) · [图像行为约定](REFERENCE.md)

- [data.py](data.py) 保存几何、标签和操作历史。[ops.py](ops.py) 提供视图与注册表。新操作用 `ImageOps.derive` 保留元数据。注册测试结束时恢复进程内的注册表，见[操作测试](../../../tests/test_plot_image_ops.py)。
- [数组适配](_arrays.py)用 `aligned_values` 和 `aligned_mask` 按类型对齐。方形分箱同样需要转置。普通数组维持原方向。用[分箱测试](../../../tests/test_plot_image_bins.py)同时覆盖方形、矩形和非等距网格。
- 运行时避免导入计算器。通过 [`_types.py`](_types.py) 解析延迟注解。检查[导入边界](../../../tests/test_image_boundary_contract.py)和[公开类型](../../../tests/test_plot_image_typehints.py)。
- 公开方法文档应给出参数、返回值、示例和对应函数，见[文档契约](../../../tests/test_plot_image_docs.py)。修改颜色映射时核对[图像和色条的归一化](../../../tests/test_plot_image_logscale.py)。
