# 预览粒子、深度起伏和高亮颜色

[English](preview_effects.md) · [场景与相机指南](../pynbodyext/viz/README.zh-CN.md) · [检查射线](observation_panels.zh-CN.md)

下面三个函数均按行、列顺序返回新的显示数组。输入粒子列、实测地图和存储波段保持原样。统计和导出请使用原始测量。示例使用 NumPy 作为显示后端即可运行。

## 对比点粒子与平滑粒子

```python
import numpy as np
from pynbody.array import SimArray
from pynbodyext import viz

rng = np.random.default_rng(466)
pos = SimArray(rng.normal(size=(2000, 3)), "kpc")
mass = SimArray(rng.uniform(1, 3, len(pos)), "Msol")
h = SimArray(rng.uniform(60, 160, len(pos)), "pc")
cam = viz.Camera((0, 0, 0), (0, 0, 1), (8, 6), 6, (256, 192))
points = viz.particle_preview(cam, pos, mass)
smoothed = viz.particle_preview(cam, pos, mass, smooth=h)
assert points.shape == smoothed.shape == (192, 256)
```

请使用正交相机。无单位的位置和质量默认分别采用物理 kpc 和太阳质量。两个数组的数值均为每平方 kpc 上的投影质量，可用 `imshow(..., origin="lower")` 显示。粒子中心落在相机近端时计入，落在远端时排除。周期像选择和区域坐标平移由调用方处理。

- 默认将每个粒子分配到一个像素。探测器包含下界，排除上界。GPU 用 float32 变换相对相机中心的坐标。NumPy 复核靠近像素或深度边界的粒子，两条路径均以 float64 累加质量。
- 为每个粒子提供正的 `smooth`，或使用共同长度如 `"100 pc"`，即可在像素中心采样 pynbody 的投影三次样条核。横向支撑半径为平滑长度的两倍。请保留中心在探测器之外、支撑与其相交的粒子。沿深度先筛选粒子中心，再投影完整核。相机近端和远端处均未对核做局部截断积分。
- 投影核与 [SPH 分箱查询](../pynbodyext/calculate/bins/README.zh-CN.md)共用采样表。窄核落在相邻像素中心之间时可能完全漏掉，粗采样也可能高估峰值。图像积分与按抽样比例缩放的子样本结果均不保证恢复选区总质量。

平滑预览每块最多处理 65,536 个粒子，并按投影支撑范围进一步分批。每批候选对的预算为 524,288 个，单个宽核超过预算时允许覆盖整个探测器。NumPy 将粒子贡献分配到像素。GPU 在每个像素上只遍历其所在 8 × 8 分块的候选粒子。输入列和输出图像仍须驻留内存。即使限制了中间数组的大小，极大的平滑长度仍会增加计算量。

## 显示密度峰深度起伏并保留高亮

```python
from pynbodyext import viz
import numpy as np

x, y, z = np.indices((12, 8, 6))
rho = 1.0 + np.exp(-((z - x / 3 - y / 6) ** 2))
cube = viz.grid({"rho": rho}, axes=("x", "y", "z"),
                edges=(np.arange(13), np.arange(9), np.arange(7)))
cam = viz.Camera((6, 4, 3), (0, 0, 1), (12, 8), 6, (12, 8))
tf = viz.TransferFunction().constant(color="steelblue")
obs = viz.scene(cube).observe(viz.view(cam).peak_depth("rho").render(tf))
depth = obs.image("rho_peak_depth")
linear = viz.hdr_rgb(obs.to_frame(), white=2)
relief = viz.surface_rgb(depth, color=linear, light=(-1, 2, 3), ambient=0.25)
assert relief.shape == (8, 12, 3)
assert linear.max() > 1
```

`peak_depth` 定位沿射线首次达到最大值的位置。相邻像素中的主导结构发生变化时，图上可能出现陡坎。解释特征前请检查射线剖面。这里的明暗仅表达深度变化率，不能据此推断物理界面、温度或真实光照。

使用远离观察者时增大的正交深度。深度与两个坐标轴均应标明兼容的长度单位，也可三者都不标单位并共用同一数值尺度。光源方向的正分量分别指向右方、上方和观察者。按实际像素中心间距计算割线斜率。单侧缺测时采用另一侧，孤立样本斜率取零，深度缺测处显示黑色。设 `exaggeration=0` 可取消起伏。颜色可用一个 RGB 三元组或已配准的 RGB 数组。

`hdr_rgb` 把线性通道值除以正的白点。负值和非有限值归零，大于 1 的数值仍保留。要保留这些高亮细节，输出端需支持 HDR。常规 Matplotlib RGB 显示会将其截断。如需有界显示，可使用已有的 `obs.to_frame().to_rgb(white=..., softening=...)`。跨帧比较时请使用相同白点。

## 选择设备

`pynbodyext-core[gpu]` 和 `pynbodyext[gpu]` 都提供可选的 wgpu 支持。使用 uv 工作区时请参考[安装指南](../README.zh-CN.md)。设备还需有可用的 WebGPU 适配器和驱动。

| 三个函数通用的关键字 | 行为 |
| --- | --- |
| `backend="numpy"` | 默认方式。无需导入 GPU 库或访问设备。 |
| `backend="gpu"` | 运行计算着色器。驱动缺失或执行失败时抛出错误。 |
| `backend="auto"` | 尝试运行着色器。设备失败时发出警告并回退到 NumPy。参数错误仍会抛出。 |

GPU 路径采用 float32。SPH 累加和核查表分界附近的结果可能与 NumPy 不同。极小或极大的数值可能超出设备范围。对小图像或简单颜色缩放，设备传输与着色器准备可能比计算本身更费时。选择后端前，请用相同输入预热并比较完整调用耗时。完整科学观测无需 GPU。

### 比较端到端耗时

安装 gpu 扩展后运行 `uv run --no-sync python benchmarks/compare/viz_preview.py`。加上 `--smoke --repeats 1` 可做小规模设备检查。[基准脚本](../benchmarks/compare/viz_preview.py)使用固定种子，计时包含数据传输。下表为 Windows 上 1024 × 512 像素、预热后交替测量五组的中位数，使用 Intel Iris Xe、Vulkan、wgpu 0.31.1、NumPy 2.3.5 和两个 CPU 线程。相对 L1 为绝对误差之和除以 NumPy 结果的绝对值之和。

| 操作 | NumPy（毫秒） | GPU（毫秒） | 相对 L1 |
| --- | ---: | ---: | ---: |
| 1,000,000 个点 | 112.05 | 54.10 | 0 |
| 50,000 个点 | 6.69 | 16.89 | 0 |
| 50,000 个平滑粒子 | 482.44 | 87.87 | 1.42 × 10⁻⁷ |
| 表面光照 | 47.64 | 37.94 | 4.51 × 10⁻⁸ |
| 线性 HDR | 12.04 | 23.48 | 2.15 × 10⁻⁸ |

点投影在哪个规模开始受益于 GPU 取决于设备。这次小样本点投影和 HDR 都是 NumPy 更快。这里测的是显示耗时，无法据此推断完整科学观测的射线追踪耗时。

### 极窄核与精度范围

主机先以 float64 计算每个粒子相对最近像素中心的位移。着色器再加上像素索引差与像素间距的乘积。这样即便坐标本身已占用 float32 的大部分有效位，仍能保留很小的相对位移。若平滑长度或 `mass / smooth²` 小于 float32 的最小正规数，请使用 NumPy，或让 `auto` 发出警告后自动重算。

[回归测试](../tests/test_viz_effects.py)在 33 × 31 和 34 × 32 探测器上对比了位于像素中心与略微偏离中心的窄核。在 8 × 6 kpc 视场中，将质量为 0.001 太阳质量、平滑长度为 10⁻⁸ kpc 的粒子精确放置在中央采样点。使用 Intel Iris Xe、Vulkan 和 wgpu 0.31.1 时，33 × 31 图像峰值与 NumPy 的相对差为 2.1 × 10⁻⁸。此处检验的是**采样点处的数值**。同样窄的核若落在像素中心之间，仍可能完全漏掉。该结果不能作为其他网格或设备的通用误差上界。
