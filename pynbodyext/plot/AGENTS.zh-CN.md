# 维护绘图层

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [用法](README.zh-CN.md) · [图像显示](image/AGENTS.zh-CN.md) · [数值成像](../imaging/AGENTS.zh-CN.md)

- 遵循 [ADR-056](../../docs/adr/0056-simulation-imaging-and-figures.zh-CN.md)。绘制已测量的值，运行时不导入 `calculate` 或 `viz`。[适配器](_adapters.py)接收 `imaging._display` 发起的显式绘图请求。[依赖相机的图层](../viz/layers.py)仍由 `viz` 维护。
- [布局](panels/layout.py)区分面板名和场名。布局选项应与 [viz.panels](../viz/_panels.py) 保持一致。[几何布局](panels/geometry.py)处理规则网格、拼图和用户传入的坐标轴。保留显式指定的范围和标签。
- [RGB 像素](../imaging/image/rgb.py)不参与标量色标拟合。绘制时在显示坐标中计算[连线](panels/connections.py)。变更布局后检查[混排面板](../../tests/test_panel_rgb.py)与[跨轴连线](../../tests/test_panel_connections.py)。
- [分区图](panels/partition.py)共用一个探测器。[区域模板](panels/regions.py)从上往下读取，像素标签遵循原生图像顺序。在遮罩前按完整场拟合色标。检查[图层、插图和色条测试](../../tests/test_panel_partition.py)。
- 绘图前检查[色标分组](panels/scales.py)、单位和[色条位置](panels/colorbars.py)。将色条绑定到组内实际绘制的对象。`PanelGrid.axes` 只列出图像坐标轴，`PanelGrid.colorbars` 中同组各成员 ID 均指向同一根色条。
- [图层](panels/layers.py)和[插图](panels/insets.py)按配准后的几何信息复用已有像素。区分父图探测器坐标、插图相对位置与子视场局部坐标。检查[面板测试](../../tests/test_plot_panels.py)和[相机集成测试](../../tests/test_viz_panels.py)。
- [并合树布局](merger_tree.py)只使用只读协议中的节点查询、前驱枚举和主分支。拓扑校验与指针解析归 [SubLink](../sublink.py) 所有。保留迭代遍历，先计算布局再绘制，复用调用者提供的 `ax`。
- 单独导入并合树布局函数时不加载 pyplot、计算器或数据库。用[并合树测试](../../tests/test_plot_merger_tree.py)检查快照跳跃、子树缺口和连边顺序，用[运行时注解测试](../../tests/test_galaxy_runtime_hints.py)检查延迟导入。
