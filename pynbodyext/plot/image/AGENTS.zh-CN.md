# 维护图像显示

[English](AGENTS.md) · [绘图层](../AGENTS.zh-CN.md) · [数值成像](../../imaging/AGENTS.zh-CN.md) · [示例](README.zh-CN.md) · [图像约定](REFERENCE.zh-CN.md)

- Matplotlib 绘图对象由 [display.py](display.py) 负责，颜色查询由 [cmaps.py](cmaps.py) 负责，RGBA 合成由 [compose.py](compose.py) 负责。面向用户的带类型方法放在[显示视图](../../imaging/_display.py)。保留唯一的延迟绘图适配入口，运行时不导入计算器或 `viz`。
- 复用并导出已有的[图像类型](../../imaging/image/__init__.py)。[ImageOps.derive](../../imaging/image/ops.py) 负责保留元数据和记录操作。[注册测试](../../../tests/test_plot_image_ops.py)结束时恢复共享注册表。
- [数组辅助函数](../../imaging/image/_arrays.py)按类型对齐场和掩码。方形分箱网格也要转置，普通数组保持原行列顺序。调整图像位置后检查[分箱方向](../../../tests/test_plot_image_bins.py)与[像素范围](../../../tests/test_plot_image_pixels.py)。
- 通过 [_types.py](_types.py) 解析图像和绘图对象的延迟注解。检查[导入边界](../../../tests/test_image_boundary_contract.py)、[公开类型](../../../tests/test_plot_image_typehints.py)和[公开导出](../../../tests/test_plot_image_public_api.py)。
- 公开视图方法的文档应给出参数、返回值、示例和对应函数，见[文档契约](../../../tests/test_plot_image_docs.py)。修改色标后检查[图像和色条的归一化](../../../tests/test_plot_image_logscale.py)与[图像合成](../../../tests/test_plot_image_compose.py)。
