# 大规模正交粒子预览

[English](particle_scaling.md) · [标量粒子预览](particle_previews.zh-CN.md) · [WebGPU](preview_effects.zh-CN.md) · [可视化](../pynbodyext/viz/README.zh-CN.md)

对于固定相机，先用完整选择运行 `scene.linear(camera)`。它返回按 `[行, 列, RGB]` 排列的 float64 数组，累加每平方 kpc 的线性显示权重。合并所有图层和输入块后再统一曝光。定量测量使用科学观测或 SPH 分箱查询。

## 选择可见粒子

只按粒子中心裁剪会丢失画面边缘的信号。下例的探测器右边缘为 x = 2 kpc，而位于 x = 2.1 kpc 的粒子仍有贡献。索引返回原始行号，每列输入都要使用相同行号。

```python
import numpy as np
from pynbodyext import viz

camera = viz.Camera([0, 0, 0], [0, 0, 1], (4, 2), 2, (128, 64))
source = {
    "pos": np.array([[2.1, 0, 0], [0, 0, 0], [0, 0, 1], [8, 0, 0]]),
    "mass": np.array([3., 1., 7., 9.]),
    "h": np.array([0.2, 0.04, 0.5, 0.2]),
    "rgb": np.array([[1., 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0]]),
}
index = viz.SpatialIndex(source["pos"], support=2 * source["h"], seed=17)
rows = index.camera(camera)
assert sorted(rows) == [0, 1]
np.testing.assert_array_equal(index.camera(camera, fraction=0.5), rows[:1])
selected = {key: field[rows] for key, field in source.items()}
scene = viz.particles(source, smooth="h", color="rgb")
visible = viz.particles(selected, smooth="h", color="rgb")
linear = scene.linear(camera)
np.testing.assert_allclose(visible.linear(camera), linear)
assert linear[:, -1, 0].max() > 0
```

索引先沿模拟坐标轴计算旋转后薄层的包围盒，再按各占用网格中的最大支撑半径扩大包围盒，筛选候选网格。逐粒子检查时，中心深度须位于 `[-depth/2, depth/2)`，投影圆盘须与探测器矩形相交。点粒子包含左、下边界，排除上、右边界。即使圆盘与画幅相交，也可能没有覆盖任何像素中心。

- 设置 `min_radius_px=p` 时，采用支撑半径 `2 * np.hypot(h, p * max(dx, dy))`。`dx` 和 `dy` 为以 kpc 计的像素边长。展宽点粒子时令 `h=0`。有效支撑、位置、顺序或成员改变后重建索引。
- 固定相机时，增大 `fraction` 会按固定种子追加样本。部分样本可能漏掉罕见颜色，亮度也会改变。不可将按抽样比例倒数放大的结果用于定量分析。将标量映射为颜色时，应为完整视图和索引视图指定相同的颜色上下限。
- 周期索引对每个原始行取沿各模拟轴的最近像。索引不返回平移后的坐标。以下例子在边长 10 kpc 的周期盒中先选择行，再平移坐标供投影使用。

```python
box = 10.0
xyz = np.array([[9.9, 0., 0.], [5., 0., 0.]])
rows = viz.SpatialIndex(xyz, boxsize=box).camera(camera)
delta = xyz[rows] - camera.center
shifted = camera.center + delta - box * np.floor(delta / box + 0.5)
np.testing.assert_allclose(shifted, [[-0.1, 0, 0]])
```

各轴偏移取 `[-L/2, L/2)` 区间。如需显示多个周期副本，显式重复粒子坐标和对应数据列，再分别平移坐标。为展开后的数据建立索引时不设置 `boxsize`。

## 选择投影方法

NumPy 点投影只为三个通道定位一次像素。SPH 投影每块至多处理 65,536 个源，先剔除画幅外的投影圆盘，再让三个通道共用同一组粒子与像素配对及三次样条核权重。每批候选配对数的目标上限为 524,288 或一个极宽核的覆盖范围，两者取大。直接提供内存数组时，输入仍驻留内存。要限制输入读取量，每次投影都应提供新的分块迭代器。

使用 `backend="gpu"` 时，WebGPU 定位点粒子所在的像素，NumPy 复查有歧义的边界位置。SPH 着色器从每个 8 × 8 图块的候选列表同时累加 RGB。设备采用 float32 运算，主机以 float64 累加返回的各批结果。使用 `backend="auto"` 时，如设备任务失败，程序会发出警告并使用 NumPy 重新计算受影响的整个输入块。默认的 `backend="numpy"` 无需图形驱动。

当少量核覆盖大量像素时，可开启 `multiresolution=True` 做近似显示。令 `d = max(dx, dy)`。满足 `h < 8*d` 的核保留在原网格。对更宽的核，选择满足 `4*f*d <= h` 且探测器较短边至少有 `4*f` 个像素的最大二次幂 `f`。每个核只归入一层。粗网格以相机为中心，每轴有 `ceil(n/f) + 2` 个采样点，两端各补一个点。在原始像素中心的物理位置上进行双线性插值，重建每层后再求和。插值会影响峰值和总亮度，选用显示参数前请与同一场景的原始分辨率结果比较。

## 复现计时对照

```sh
uv run --no-sync python benchmarks/compare/particle_projection.py --gpu --repeats 5
```

仅使用 CPU 时省略 `--gpu`。快速检查可加 `--smoke --repeats 1`。[基准程序](../benchmarks/compare/particle_projection.py)从预先计算的线性权重开始，计入投影、设备传输和读回时间。每种结果都与三次独立 NumPy 标量投影对照。相对 L1 为绝对差之和除以参考值绝对值之和。

一次 Windows 实测使用 Python 3.11.15、pynbody 2.8.0、NumPy 2.3.5、两个 CPU 线程和运行 Vulkan 的 Intel Iris Xe，wgpu 版本为 0.31.1。256 × 160 探测器选中 16,384 个输入粒子中的 4,916 个。输入中有 256 个粒子的平滑长为 8 到 22 像素宽。建索引耗时 3.89 ms，表中索引方案用时只计入查询、收集数据行和投影。各项时间为预热后交替运行五次的中位数。

| 投影 | 用时（ms） | 跟踪峰值（MiB） | 相对 L1 |
| --- | ---: | ---: | ---: |
| NumPy 三次标量调用 | 180.46 | 26.62 | 0 |
| NumPy 共用 RGB 投影 | 69.70 | 31.82 | 4.23 × 10⁻¹⁷ |
| NumPy 索引 RGB 投影 | 62.09 | 31.40 | 6.84 × 10⁻¹⁷ |
| NumPy 多分辨率 | 37.31 | 19.77 | 2.33 × 10⁻⁴ |
| WebGPU 共用 RGB 投影 | 26.61 | 3.85 | 4.44 × 10⁻⁸ |
| WebGPU 多分辨率 | 67.68 | 3.52 | 2.33 × 10⁻⁴ |

在此样本中，共用 NumPy 投影缩短了时间，也增加了跟踪到的内存分配峰值。多分辨率使设备路径变慢。内存由单独运行的 Python `tracemalloc` 测量，可能漏掉原生和设备分配。用时和误差都取决于场景、探测器和设备。
