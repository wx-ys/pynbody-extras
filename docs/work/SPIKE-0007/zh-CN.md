# SPIKE-0007 · 分离模拟成像与 Matplotlib 绘图

[English](en.md) · [ADR-056](../../adr/0056-simulation-imaging-and-figures.zh-CN.md) · [议题 #118](https://github.com/wx-ys/pynbody-extras/issues/118) · [验证记录](handoff.md)

## 结果

[FEAT-0068](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0068/zh-CN.md) 实现了本次评审提出的数值成像与 Matplotlib 绘图分离。

[PR #119](https://github.com/wx-ys/pynbody-extras/pull/119) 于 2026-12-23 合并（`bdb3692`）。[验证记录](handoff.md)

## 范围

规划从模拟生成数组、独立排布图形所需的数值层、计算器和导入层变更。
本次交付供评审的架构决策。代码迁移、新增公开方法和调整默认绘图行为另行实施。

## 验收标准

- [x] 梳理 BinND、直接 SPH、三维沉积和相机观测通往共用数组接口的路径，展示各自的采样差异。
- [x] 明确排布、标签、刻度、共享色条、比例尺、叠加标注和局部放大的归属。区分显示、读取窗口和重新测量。
- [x] 记录依赖顺序、兼容原绘图调用的选项、回放风险、分阶段迁移和各阶段的停止条件。
- [x] 结合现有契约评估 yt 的相关设计，提供可运行的基准对照及后续实施检查。

维护者于 2026-12-23 同意 ADR-056。实施与更新后的验证见 [FEAT-0068](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0068/zh-CN.md)。

## 在 `1ff5ab9` 复现迁移前的基准

在项目环境中用 Agg 后端运行下面的代码。24 个生成点位于单位立方体中心。
固定 x 和 y 后，两段视线路径各长 1 kpc，因此 Voronoi 积分恰好等于单位面积上的分箱质量。
这一相等关系依赖特定几何。在间距为 1 kpc 的网格上使用 0.38 kpc 的平滑长时，
格心取样的 SPH 可能给出大得多的数值。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext import viz
from pynbodyext.calculate import Bin1D

gas = pynbody.new(gas=24)
ijk = np.indices((4, 3, 2)).reshape(3, -1).T
values = 1.0 + ijk @ [1, 10, 100]
gas["pos"] = SimArray(ijk + 0.5 - [2, 1.5, 1], "kpc")
gas["mass"] = SimArray(values, "Msol")
gas["rho"] = SimArray(values, "Msol kpc^-3")
gas["smooth"] = SimArray(np.full(24, 0.38), "kpc")
x = Bin1D("x", "-2 kpc", "2 kpc", 4)
y = Bin1D("y", "-1.5 kpc", "1.5 kpc", 3)
camera = viz.Camera((0, 0, 0), (0, 0, 1), (4, 3), 2, (4, 3))

bins = (x @ y)(gas)
maps = {
    "Binned": viz.image(bins, key="mass.sum.density"),
    "SPH": viz.image(bins.sph_render(wrap=False)["mass.density"]),
}
request = viz.view(camera).integral("rho", name="column")
scene = viz.scene(gas).voronoi(fields=("rho",))
obs = scene.observe(request)
maps["Voronoi"] = obs.image("column")
array = maps["Voronoi"].data
assert all(m.shape == (3, 4) for m in maps.values())
np.testing.assert_allclose(array, maps["Binned"].data)
np.testing.assert_allclose(array[0], [102, 104, 106, 108])
grid = viz.panels(maps, shared=True, unit="Msol kpc^-2")
assert all(grid[k].artist.norm is grid["Binned"].artist.norm for k in maps)
grid.figure.canvas.draw()
```

## 评审与验证

首像素的分箱和 Voronoi 结果都是 102，SPH 约为 337.27，单位均为太阳质量每平方千秒差距。
各算法应分别与自身参考实现比较。显示层则应验证它们共用同一归一化对象。

分别评审新增 `imaging` 层、显式延迟绘图导入和半像素变化。[交接记录](handoff.md)
附有两段检验拟议行为的代码，在当前基准上都应失败。后续实施从
[导入](../../../tests/test_package_layers_contract.py)、[图像方向](../../../tests/test_plot_image_bins.py)、
[图层](../../../tests/test_viz_panels.py)、[SPH](../../../tests/test_sph_multifield.py)、
[共用射线](../../../tests/test_viz_shared_rays.py)、[回放](../../../tests/test_volume_posts.py)
和[存储](../../../tests/test_viz_storage.py)测试开始。
