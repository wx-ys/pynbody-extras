# 维护绘图层

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [图像子目录](image/AGENTS.zh-CN.md)

- [并合树布局](merger_tree.py) 只使用只读协议中的节点查询、前驱枚举和主分支。拓扑校验与指针解析归 [SubLink](../sublink.py) 所有。保留迭代遍历，长分支应能超过 Python 递归深度。
- 布局完成后才绘制。调用者提供 `ax` 时复用该坐标轴。单独导入布局函数应避免加载 `pyplot`、计算器或数据库。
- [布局与绘图测试](../../tests/test_plot_merger_tree.py)覆盖快照跳跃、子树缺口和连边顺序。[运行时注解测试](../../tests/test_galaxy_runtime_hints.py)在新进程中检查延迟导入。
