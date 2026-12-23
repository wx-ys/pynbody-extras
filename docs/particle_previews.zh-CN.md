# 预览粒子与批量测量 SPH 图

[English](particle_previews.md) · [可视化](../pynbodyext/viz/README.zh-CN.md) · [粒子加权查询](../pynbodyext/calculate/bins/README.zh-CN.md#比较加权分布)

交互显示粒子时，用 `viz.SpatialIndex` 取得原始行号。
定量测图时，在完整的科学样本上运行 `bins.sph_render.query`。两项操作可独立使用。

## 逐步细化预览

示例使用边长 10 kpc 的周期立方盒。索引单独维护显示顺序，快照内的行序保持不变。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext import viz

rng = np.random.default_rng(105)
gas = pynbody.new(gas=1000)
gas["pos"] = SimArray(rng.uniform(0, 10, (len(gas), 3)), "kpc")
gas["smooth"] = SimArray(np.full(len(gas), 250.0), "pc")
gas["mass"] = SimArray(rng.lognormal(size=len(gas)), "Msol")
gas["temp"] = SimArray(rng.uniform(100, 8000, len(gas)), "K")
gas["vel"] = SimArray(rng.normal(0, 40, (len(gas), 3)), "km s^-1")
gas.properties["boxsize"] = SimArray(10.0, "kpc")

index = viz.SpatialIndex(
    gas["pos"], cells=8, seed=42,
    boxsize=gas.properties["boxsize"], support=2 * gas["smooth"],
)
first = index.sample(0.05)
more = index.sample(0.25)
np.testing.assert_array_equal(first, more[:len(first)])
extra_positions = gas["pos"][more[len(first):]]
local_rows = index.sphere([0, 5, 5], "1 kpc", fraction=0.5)

cam = viz.Camera((5, 5, 5), (0, 0, 1), 8, 8, 96)

def preview(rows):
    return viz.particle_preview(
        cam, gas["pos"][rows], gas["mass"][rows], smooth=gas["smooth"][rows]
    )

partial = preview(first)
partial += preview(more[len(first):])
np.testing.assert_allclose(partial, preview(more), rtol=1e-12)
```

- 位置数组形状为 `(N, 3)`。裸长度以 kpc 为单位。`boxsize` 可传一个长度或三个方向的周期，距离按最近周期像计算。省略时使用开放边界。`support` 可传统一半径或 N 个粒子各自的半径。默认值为零，按粒子中心筛选。若核的支撑半径是平滑长的两倍，先考虑平滑长下限，再传入有效平滑长的两倍。
- 规则网格每个方向划分为 `cells` 份，仅存储有粒子的单元。索引用独立的随机数生成器打乱各单元内部顺序，再按各单元的抽样进度交错排列。固定输入行序、几何、参数与种子可复现样本。索引拥有自己的几何副本。位置、支撑半径、成员或行序改变后需重建。
- 抽样比例范围为零到一。每次返回显示顺序中前 `ceil(fraction * N)` 项对应的原始行号。提高比例会在末尾追加行。低比例抽样可能漏掉稀有结构，也无法保证质量或速度分布保持不变。
- 球选先按各单元中粒子的包围盒与最大支撑半径筛选，再逐粒子判断到球心的距离是否小于等于查询半径与该粒子支撑半径之和。跨越周期边界时每个原始行号只返回一次。同位置的不同粒子保留各自行号。抽样比例作用于命中的粒子，每个选区单独排序。渲染器负责绘制周期副本。
- `particle_preview` 按相机深度裁剪，只绘制输入坐标，不自动复制周期像。示例的取景范围位于盒内。相机固定时，投影质量等可加量可以只累加新增的行。相机改变后要重新计算。累加完成后再应用色标。

## 在完整样本上测量

沿用前面的 `gas`。投影面覆盖整个模拟盒，速度分量沿模拟坐标系的 z 轴。

```python
from pynbodyext.calculate import Bin1D

x = Bin1D("x", "0 kpc", "10 kpc", 96)
y = Bin1D("y", "0 kpc", "10 kpc", 64)
bins = (x @ y)(gas)
maps = bins.sph_render.query(
    "mass.density", "temp.mean@mass", "vz.mean@mass", "vz.disp@mass", "vz.icdf50@mass"
)
temperature = maps["temp.mean@mass"].image
assert temperature.data.shape == (64, 96)
```

默认按网格中心取样。每个薄层只遍历一次粒子与网格的配对，各标量字段（包括密度的分子）共用单元编号、粒子行号和核贡献。每个字段独立筛选有限值及有效权重。温度缺测不会影响速度均值。归一化统计拒绝负权重，无有效支撑时返回 NaN。空单元的加总为零。网格中心取样可能错过未分辨的核，解释投影质量前应检查网格间距对结果的影响。

计算会在薄层之间释放配对数组。内存峰值还包括变换后的列、输出图和单个密集网格行的开销。内存不足时可减少每批字段数。自定义派生回调可能触发额外查询。显式选择 `sampling="pynbody"` 时保留上游的像素分配规则及限制。

## 核对性能与数值一致性

从仓库根目录运行[合成数据基准](../benchmarks/compare/sph_fields.py)。程序先将各图的数值、缺测像素与单位同逐项请求的结果核对，再报告耗时中位数及 Python 跟踪到的分配峰值。该峰值可能漏计原生内存。空间索引还会对照直接距离计算检查球选结果。

```sh
uv run --no-sync python benchmarks/compare/sph_fields.py
uv run --no-sync python benchmarks/compare/sph_fields.py --numpy --size 4096 --repeats 3
```

一次 Windows 实测使用 Python 3.11.15、NumPy 2.3.5 和 pynbody 2.8.0，单线程在 192 × 192 的网格上测量五个字段。两次对照的数值、缺测像素和单位均完全一致，邻域配对构建次数都从 30 次降到 6 次。

| 配对实现 | 粒子数 | 重复次数 | 分别请求 → 合批的耗时中位数 | 跟踪到的内存峰值 |
| --- | ---: | ---: | ---: | ---: |
| 原生 | 16,384 | 5 | 211.67 → 140.57 ms | 10.30 → 12.45 MiB |
| NumPy | 4,096 | 3 | 141.81 → 43.23 ms | 6.60 → 6.34 MiB |

两行的输入规模不同，请在每行内比较。原生版减少了构建几何的耗时，同时保留了更多字段数据，内存峰值有所上升。
