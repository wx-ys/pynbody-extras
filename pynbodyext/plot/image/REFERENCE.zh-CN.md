# 图像约定

[English](REFERENCE.md) · [示例](README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md) · [共用术语](../../../CONTEXT.zh-CN.md)

## 数组和探测器几何

[ImageData](../../imaging/image/data.py) 保存二维标量数组。`pynbodyext.imaging.image` 与
`pynbodyext.plot.image` 导出同一个类。用[数值成像层](../../imaging/README.zh-CN.md)测量像素时
无需加载 Matplotlib。[绘图层](../README.zh-CN.md)负责展示已测量的值。

| 对象 | 约定 |
| --- | --- |
| 数组 | 形状为 `(ny, nx)`，通过 `data[y, x]` 索引。相机分辨率和探测器像素按 `(x, y)` 排列。 |
| 网格 | `x_edges` 和 `y_edges` 长度分别为 `nx + 1` 和 `ny + 1`。显式指定时需同时提供两轴边界。支持对数、分位数和其他非等距边界。 |
| 范围 | 单独提供 `(xmin, xmax, ymin, ymax)` 时生成等距边界。已给定边界时由边界决定范围，额外传入的范围须与之相符。 |
| 间距 | 等距网格的 `pixel_size` 返回 `(dy, dx)`。非等距网格需从边界逐个计算宽度。 |
| 元数据 | `x_label`、`y_label`、`x_units` 和 `y_units` 描述坐标轴。`label` 与 `units` 描述图中物理量。`conversion_context` 提供单位换算需要的 `a`、`h` 等参数。 |

没有边界时，`image.extent` 保持为 `None`。栅格图和网格图覆盖
`[0, nx] × [0, ny]`，等值线和像素标注使用 `i + 0.5` 作为中心。
与原先 Matplotlib 的默认值相比，单图位置移动了半个像素。
若需整幅图使用原来的像素中心，在构造图像时传入
`extent=(-0.5, nx-0.5, -0.5, ny-0.5)`。只给 `display.imshow` 传 `extent`
仅会改变此次绘制的对象。

### 分箱方向

带类型的 `BinsArray` 网格按 `(x, y)` 排列。`ImageData.from_bins(bins2d, "mass.sum")`、
`bins2d["mass.sum"].image` 和 `as_image` 都会转置一次，方形网格也遵循该规则。
`BinNDResult.imshow` 通过[绘图适配器](../../calculate/bins/plot.py)调用 `image.display.draw()`。

[对齐函数](../../imaging/image/_arrays.py)对掩码、信号、噪声场和合成图的第二幅图使用相同规则。
普通数组按图像顺序读取。矩形数组可通过形状发现错误转置，方形数组无法据此判断。
建议直接传入保留分箱元数据的场。

## 处理与历史

[ImageDataView](../../imaging/image/ops.py) 转发数据、几何信息、单位和标签。
`ImageOps.derive` 返回新图像，在 `image.ops` 中追加 `ImageOp(name, params)`。
操作改变形状时需提供新边界。`image.with_data(values)` 替换形状相同的数值并保留已有历史。
`repr(image)` 概括处理步骤。`ImageData.views()` 列出已注册的视图类。
可用 `ImageData.register_ops` 在进程共享的注册表中增加视图，见[扩展示例](README.zh-CN.md)。

| 操作 | 作用 |
| --- | --- |
| [平滑与重采样](../../imaging/image/smooth.py) | `image.process.smooth.gaussian(fwhm=2)` 对有效像素滤波。非等距网格的 `kernel_scale()` 返回 `None`。使用物理宽度要求两轴等距且有单位。 |
| [点扩散函数](../../imaging/image/psf.py) | `gaussian_psf` 构造卷积核，`convolve_psf` 进行卷积。维纳和 Richardson–Lucy 反卷积可能放大噪声。 |
| [噪声](../../imaging/image/noise.py) | 高斯噪声的 `sigma` 与 `snr` 需二选一，二者满足 `sigma = abs(data) / snr`。泊松噪声的方差为 `(data + background) / exposure`。用 `rng` 控制可复现性。两者均遵循掩码，保留非有限像素。 |
| [自适应分箱](../../imaging/image/adaptive.py) | PowerBin 按信号或信噪比平方划分区域。`AdaptiveMap.bin_num` 记录像素归属，`bin_value`、`bin_capacity`、`bin_count` 描述各区域。`value` 与 `data` 指向同一个回填数组。未分配像素保留非有限值。`to_image_data()` 保留原网格几何。 |
| [形态测量](../../imaging/image/morphology.py) | `image.process.morphology.gini` 和 `m20` 接受选择掩码。设置 `surface_brightness=True` 时按像素面积积分。 |
| [图像合成](compose.py) | `image.process.compose(other)` 请求生成 RGBA 图。`create_map_mask` 在 `line_angle` 指定的方向上创建互补掩码。过渡宽度为对角线长度的比例，非正宽度给出锐利分界。`blend_images`、`blend_stack` 与 `compose_maps` 用于合并图层。 |

## 显示与配色

`compose_maps` 对分别着色的两个图层进行交叉淡化。掩码值为 `w` 时，两层权重依次为
`w` 和 `1 - w`，按相同权重对不透明度和预乘不透明度的 RGB 插值。
返回的 RGBA 使用未预乘的 RGB，两层的贡献均为零时返回全透明黑色。
两个不透明图层在整个过渡带内仍完全不透明，因此黑白各半得到灰色
`(0.5, 0.5, 0.5, 1)`。默认情况下，非有限样本的覆盖度为零。测量时应使用原始标量图。

[显示视图](../../imaging/_display.py)与数值操作一同注册。`image.display.normalize()`
生成记录了拉伸步骤的新标量图。`to_rgba` 将数值映射为颜色。
[绘图函数](display.py)按需调用 Matplotlib。`display.draw` 在等距网格上选用 `imshow`，
在非等距网格上选用 `pcolormesh`。`display.contour(ax=ax, levels=..., filled=...)`
使用分箱中心，返回等值线集合。`AdaptiveMap.display` 将绘图交给回填后的图像。
`imshow_compose` 绘制 RGBA 合成图时默认采用第一幅图的等距范围。缺少边界或边界不等距时使用
像素坐标。显式指定的显示范围优先。

- `add_colorbar(artist, loc="bottom")` 与 `image.display.add_colorbar` 接收绘图对象或图像。绘图方法也接受 `colorbar=True` 或位置名及 `colorbar_kwargs`。同一坐标轴上的多个色条共用分隔器。可调节 `size`、`pad`、`label_pad` 和 `tick_label_size`。[面板分组](../panels/scales.py)共用同一个归一化对象，色条绑定到实际绘制的图像。
- `log=True` 与 `norm="log"` 使用正值样本或显式范围。自动选择的等值线级别呈等比数列。已有绘图对象决定色条的刻度，两者冲突时会报错。以零为中心的 `symmetric=True` 与对数刻度互斥。其他可用名称包括当前版本支持的 `linear`、`symlog`、`logit` 和 `asinh`。
- `MapStyle` 接受归一化对象或非线性拉伸。`norm_for` 为可逆拉伸匹配色条。直方图均衡化无法逐值求逆，因此定量面板拒绝该选项。
- [色图](cmaps.py)包括 `sauron` 和 `sauron_r`，别名为 `vel_cmap` 和 `vel_cmap_r`。SAURON 和 ATLAS³D 使用的速度色图由 Michele Cappellari 与 Eric Emsellem 于 2001 年在莱顿设计，引用时应注明原作者。`SAURON_POSITIONS` 和 `SAURON_RGB` 给出以绿色为中点的 11 个控制点。见[来源与项目配色](../../../docs/plot_colors.zh-CN.md)。

## 公开类型与导入

[数组类型](../../imaging/image/_types.py)定义 `MapLike`、`MaskLike` 和 `KernelWidth`。
[显示注解](_types.py)涵盖图像、网格、等值线、散点和色条对象。
用 `resolve_type_hints` 解析延迟注解。计算器自行注册分箱类型名。
数值成像和绘图层在运行时均不导入计算器。见[公开类型检查](../../../tests/test_plot_image_typehints.py)
和[方法文档约定](../../../tests/test_plot_image_docs.py)。
