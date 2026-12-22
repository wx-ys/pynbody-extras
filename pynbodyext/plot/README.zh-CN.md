# 绘图

[English](README.md) · [包导航](../README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md)

二维数组、分箱图和掩码的处理见[图像与扩展操作](image/README.zh-CN.md)。
笛卡尔与 Voronoi 直接成像、多场传递函数和相机轨迹动画见[体渲染](../../docs/volume_rendering.zh-CN.md)。
单元内梯度、前景气体对星光的衰减和固定相机时间序列见[星气联合渲染与多快照演化](../../docs/evolving_volumes.zh-CN.md)。
整单元质量守恒、AB 波段恒星族合成和前景尘埃消光见[直接星光](../../docs/conservative_starlight.zh-CN.md)。
并合树的布局与绘制见 [merger_tree.py](merger_tree.py)。

给定一棵包含目标子晕的 `SubLinkTree` 或 `StoredTree`，用快照编号和
该快照内的 `SubfindID` 指定根节点。

```python
from pynbodyext.plot.merger_tree import layout_merger_tree, plot_merger_tree

root = (99, 7)
layout = layout_merger_tree(tree, root=root)
print(layout.main_branch)
ax = plot_merger_tree(tree, root=root, labels=True)
```

布局按叶节点数分配横向宽度，纵坐标保留实际快照间距。虚线标出跨越一个或多个
中间快照的连边。只需要坐标或主分支时，调用 `layout_merger_tree` 即可。
