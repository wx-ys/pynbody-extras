# Plotting images, volumes and merger trees

[中文](README.zh-CN.md) · [Package map](../README.md) · [Maintenance](AGENTS.md)

See [image processing](image/README.md) for arrays, binned maps and masks.
See [volume rendering](../../docs/volume_rendering.md) for a shared camera,
multi-field transfer functions and an AREPO example.
Use [merger_tree.py](merger_tree.py) to compute or draw a tree layout.

Given a `SubLinkTree` or `StoredTree`, select a root by its snapshot number
and its `SubfindID` within that snapshot.

```python
from pynbodyext.plot.merger_tree import layout_merger_tree, plot_merger_tree

root = (99, 7)
layout = layout_merger_tree(tree, root=root)
print(layout.main_branch)
ax = plot_merger_tree(tree, root=root, labels=True)
```

The layout assigns horizontal width by leaf count and preserves the actual
snapshot spacing vertically. Dashed edges skip at least one intermediate
snapshot. Use `layout_merger_tree` alone for the coordinates or main branch.
