# pynbodyext · 星系模拟分析与可视化

[English](README.md) · [安装](#安装) · [快速开始](#快速开始) · [专题指南](docs/README.zh-CN.md) · [仓库地图](#仓库地图)

用同一套粒子选择测量星系质量、结构和演化，生成剖面与模拟观测，并按输入和配方追溯每次保存的结果。

## 安装

在新的 **Python 3.11+** 虚拟环境中，从仓库根目录运行。Windows 使用旧代码页时先设置 `$env:PYTHONUTF8 = "1"`。

```sh
python -m pip install -e .
python examples/first_analysis.py
```

示例无需下载，得到 30 kpc 内恒星质量 100 M☉ 和半质量半径 1 kpc。
图像工具可安装 `".[image]"`，本地数据库用 `".[store]"`，远端用 `".[postgres]"`。
完整发行包用 `python -m pip install -e . -e ./packages/pynbodyext`。
旧版用户先看[迁移步骤](docs/design/installation-matrix.md#supported-source-installation-and-migration)。
引力和 `vcirc` 需要[原生扩展](cpp/README.zh-CN.md)和 C++17 编译器。

## 快速开始

### 第一次分箱

依次运行以下 Python 代码。先在内存中创建三颗恒星，前两颗落在同一个 x 区间，合计质量为 4 M☉。

```python
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D

sim = pynbody.new(star=3)
sim["pos"] = SimArray([[0.2, 0, 0], [0.8, 0, 0], [1.5, 0, 0]], "kpc")
sim["mass"] = SimArray([1.0, 3.0, 5.0], "Msol")

axis = Bin1D("x", edges=[0, 1, 2])
bins = axis(sim)
assert bins["mass.sum"].tolist() == [4.0, 5.0]
columns = bins.query("count", "mass.mean")
assert columns["count"].tolist() == [2, 1]
assert columns["mass.mean"].tolist() == [2.0, 5.0]
```

`axis["mass.sum"]` 创建可在其他快照上运行的配方，`bins["mass.sum"]` 读取已经测量的列。
一次取多列可用 `bins.query`。

### 测量恒星质量与半质量半径

如果使用真实数据，请先确定星系中心并处理周期边界。以下两项测量共用 30 kpc 球内的恒星选区。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import ParamContain, ParamSum

stars = FamilyFilter("star") & Sphere("30 kpc")
mass = ParamSum("mass")
r50 = ParamContain(0.5, method="inverted_cdf")
job = Pipeline({"mass": mass, "r50": r50}).filter(stars)
result = job.run(sim)
print(result.value["mass"].in_units("Msol"), result.value["r50"].in_units("kpc"))
```

这三颗恒星总质量为 **9 M☉**，前两颗只有 4 M☉，累积质量首次达到一半的位置是 **1.5 kpc**。
`inverted_cdf` 取这个采样半径，与 `r.icdf50@mass` 一致。
默认方法先扣除首个权重再插值，粒子质量不等时两者可能有明显差异。投影半径用 `cal_key="rxy"`。

用 `job(sim)` 直接取值，或用 `job.run(sim)` 获取带诊断信息的结果。
如果孔径由某一族粒子决定，请参考[嵌套选区](pynbodyext/filters/README.zh-CN.md)。
将[可逆变换](pynbodyext/transforms/README.zh-CN.md)绑定到流水线，退出时会恢复原坐标系。
单独执行带变换的属性计算时，成功后变换可能仍然生效。

### 图像后处理与可视化

沿用上面的 x 轴，再加一条 y 轴得到质量图。图像按 y 行、x 列存放。

```python
from pynbodyext import viz

grid = axis @ Bin1D("y", edges=[-1, 1])
mass_map = grid["mass.sum"]
image = viz.image(mass_map(sim))
assert image.data.tolist() == [[4.0, 5.0]]
```

## 接下来做什么

| 目标 | 入口 |
| --- | --- |
| 从粒子生成图像 | [二维分箱与投影](docs/particle_recipes.zh-CN.md) · [观测面板](docs/observation_panels.zh-CN.md) |
| 比较快照和复用结果 | [研究与数据库](docs/database.zh-CN.md) · `python examples/save_results.py` |
| 查找方法和假设 | [专题指南](docs/README.zh-CN.md) · [离线查询](docs/agent/disclosure.zh-CN.md) · [示例](examples/README.zh-CN.md) |

## 仓库地图

从[包地图](pynbodyext/README.zh-CN.md)查用法，从[开发入口](AGENTS.zh-CN.md)查流程。
用[源码查询](docs/agent/locate.zh-CN.md)定位实现与测试。扩展前核对[公共契约](CONTEXT.zh-CN.md)和[设计决策](docs/design/README.zh-CN.md)。
