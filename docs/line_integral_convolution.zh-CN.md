# 用线积分卷积读取矢量场

[English](line_integral_convolution.md) · [相机矢量](vector_views.zh-CN.md) · [数值成像](../pynbodyext/imaging/README.zh-CN.md)

线积分卷积（LIC）在有测量值的区域显示矢量场的局部走向。对称卷积核在所有矢量反号后给出相同的纹理。要分辨内流和外流，需要有正负的色标或箭头。

## 先试一个旋转场

```python
import numpy as np
from pynbodyext import viz
from pynbodyext.imaging.image import line_integral_convolution

# Solid-body rotation in the detector plane
y, x = np.mgrid[-40:40, -60:60] + 0.5
u = viz.ImageData(-y, extent=(-6, 6, -4, 4), x_units="kpc", y_units="kpc", units="km s^-1")
v = u.with_data(x)
texture = line_integral_convolution(u, v, steps=16, step=0.8, seed=42)
assert texture.shape == (80, 120) and texture.units is None

speed = u.with_data(np.hypot(x, y))
panel = viz.panels({"speed": speed, "u": u, "v": v}, fields=["speed"])["speed"]
layer = panel.lic("u", "v", steps=16, step=0.8, seed=42, alpha=0.35)
np.testing.assert_allclose(layer.get_array(), texture.data)
panel.vectors("u", "v", step=12)
```

[数值函数](../pynbodyext/imaging/image/lic.py)返回独立的标量 ImageData。[面板图层](../pynbodyext/plot/panels/layers.py)按第 2 和第 98 百分位拉伸灰度纹理，叠加到底图，色条仍对应原测量量。用 `layer.set_visible(False)` 可单独查看底色。若已有配准的正交相机，且三个分量采用相同的有效样本和权重，也可直接用 `panel.lic("vx", "vy", "vz")` 投影世界坐标分量。

## 绑定两列分箱场

先将气体移至中心参考系、扣除系统速度，用同一个旋转矩阵变换位置和速度，再选取需要的视线深度。下例假设盘法向沿 +z，屏幕为 x–z 平面，气体含质量列。

```python
from pynbodyext.calculate import Bin1D
from pynbodyext.extensions.posts.lic import LineIntegralConvolution

x = Bin1D("x", "-20 kpc", "20 kpc", 400)
z = Bin1D("z", "-12 kpc", "12 kpc", 240)
source = (x @ z).select("vx.mean@mass", "vz.mean@mass")
op = LineIntegralConvolution("vx.mean@mass", "vz.mean@mass", seed=42)
plan = op(source)
```

用 `plan(gas)` 计算纹理，或对独立的已选列调用 `op.apply(source(gas))`。一个[通用值 Post](../pynbodyext/extensions/posts/lic.py)把两列名称都记入配方。ImagePost 只接收一张标量图，设置必须是静态值。同一通用值 Post 也可从一份 Observation 选择两张图，无需把第二个计算器塞进设置。已有实时分箱时，可直接将两个场传给 `line_integral_convolution`。带类型的场只从 (x, y) 转成一次 [y, x]。空箱中未定义的均值仍留空。

## 观测侧视星系

准备名为 `volume` 的笛卡尔或 Voronoi 体数据。位置使用物理 kpc，本动速度使用 km/s。磁场向量与速度使用相同基底。对每个气体单元，在定心和扣除系统速度后计算 `vr = dot(r, v) / norm(r)`，屏蔽原点。投影前计算 `babs = norm(B)`。应保留所有可能影响视线的 Voronoi 生成点。

```python
from pynbodyext import viz

cam = viz.Camera((0, 0, 0), (0, -1, 0), (80, 60), 12, (640, 480), north=(0, 0, 1))
request = (
    viz.view(cam)
    .vector("vel", components=("vx", "vy", "vz"))
    .vector("mag", components=("bx", "by", "bz"))
    .mean("vel.horizontal", weight="rho", name="u")
    .mean("vel.vertical", weight="rho", name="v")
    .mean("mag.horizontal", weight="rho", name="bu")
    .mean("mag.vertical", weight="rho", name="bv")
    .mean("vr", weight="rho", name="radial")
    .mean("babs", weight="rho", name="strength")
)
obs = viz.scene(volume).observe(request)
grid = viz.panels(obs, fields=["radial", "strength"],
                  styles={"radial": {"cmap": "RdBu_r", "vmin": -240, "vmax": 240},
                          "strength": {"cmap": "magma", "norm": "log"}})
grid["radial"].lic("u", "v", seed=274)
grid["strength"].lic("bu", "bv", seed=275)
```

每张图都以密度乘路径长度为权重做归一化平均。纹理沿**平均投影矢量**排列，磁场底色表示**三维场强的平均值**。反向分量可能抵消。分析弱投影信号时应另行标出，或给出明确阈值后遮罩。正径向速度表示朝外的本动。投影流线和像素数都不能给出质量通量。单个快照也无法确定粒子的运动轨迹。

## 经典算法与限制

将带方向的像素间距 Δx、Δy 换成同一单位，对 (u/Δx, v/Δy) 做双线性插值，每个积分阶段都归一化。从像素中心出发，沿正反两个方向使用二阶 Runge–Kutta 中点法。对每个有效位置 pₖ，以权重 wₖ 累加白噪声 T，输出 Σ wₖ T(pₖ) / Σ wₖ。中心只计一次，遇到最外侧像素中心、缺测、掩膜或停滞点即终止。计算量为 O(nx ny steps)，分批处理起点以限制临时数组大小。

- `kernel="box"` 等权。默认 `"hann"` 使用 (1 + cos(πk/(steps+1))) / 2，突出局部切向。建议从每侧 16 步、每步 1 像素开始。减小步长有助于跟踪高曲率区域，在步数固定时也会缩短窗口。随机种子只改变纹理。
- 分量单位应兼容，坐标应为均匀笛卡尔网格。角坐标或非均匀数据应先投影到合适的平面。边界一致不能证明独立图像来自同一参考系。处理参数 `mask=True` 的像素参与计算，NumPy 掩膜数组中掩膜为真的像素则被排除。
- 解读结构前，建议改变一次视线深度和随机种子。薄层和厚层可能因视线叠加而出现不同走向。积分半长为 `steps * step` 像素。若要在方形像素上保持物理长度，应随探测器分辨率调整。

## 选择静态算法

数值函数、配方和面板都用 `method` 指定算法。

```python
fast = line_integral_convolution(u, v, method="fast", seed=42)
layer.set_visible(False)
streaks = panel.lic("u", "v", method="frolic", density=0.008, seed=42)
op = LineIntegralConvolution("vx.mean@mass", "vz.mean@mass", method="enhanced")
```

| 方法 | 如何解读纹理 |
| --- | --- |
| [经典 LIC](https://cgl.ethz.ch/teaching/scivis_common/Literature/CabralLeedom93.pdf) · `classic` | 逐像素直接积分，提供稠密的参考纹理。 |
| [Fast LIC](https://doi.org/10.1145/218380.218448) · `fast` | 在复用的长流线上滑动等权窗口或 Hann 窗口。会对邻近采样求平均，因此采样位置与经典 LIC 有差异。 |
| [Enhanced LIC](https://vtk.org/doc/release/6.0/html/classvtkLineIntegralConvolution2D.html) · `enhanced` | 在两次 LIC 之间做考虑掩膜的八邻域拉普拉斯滤波。显示时拉伸对比度可突出细节。 |
| [OLIC](https://www.cg.tuwien.ac.at/research/publications/1996/Wegenkittl-1996-AFR/) · `olic` | 用非对称斜坡核对稀疏脉冲卷积，亮端指向下游。 |
| [FROLIC](https://www.cg.tuwien.ac.at/research/vis-dyn-syst/frolic/frolic_crc.pdf) · `frolic` | 仅从种子点出发追踪流线，用重叠的小圆片近似有向条纹。 |

只有两种有向方法接受 `density`，表示每个像素成为种子点的概率，默认 0.005。这两种方法都应省略 `kernel`。沿整条纹理的亮度趋势判断方向。长度固定，无法表示速度大小。对磁场而言，亮端表示投影磁场的指向。[yt](https://yt-project.org/doc/visualizing/callbacks.html) 也支持将双分量 LIC 叠加到标量测量上。

## 推进时间序列

[UFLIC](https://ntrs.nasa.gov/citations/20020047555) 接收**速度**序列。有多期测量时，优先直接传入各期数据。只有两期时，可以先把图像配准到同一物理网格，分别定心、扣除整体运动，保持固定相机基底，再做演示。下例的两组 ImageData 为 `u0, v0` 和 `u1, v1`，坐标轴均相同，以 kpc 表示，速度均为 km/s。`dt_myr` 是实际经过的时间，单位 Myr。裸数组的单位是每个给定时间单位经过的像素数。

```python
from pynbodyext.imaging.image import unsteady_line_integral_convolution

def between(first, last, count):
    return [first.with_data((1 - t) * first.data + t * last.data)
            for t in np.linspace(0, 1, count + 1)]

times = np.linspace(0, dt_myr, 33)
frames = unsteady_line_integral_convolution(
    between(u0, u1, 32), between(v0, v1, 32),
    times=times, step=1.0, lifetime=2, seed=274,
)
assert len(frames) == 33
```

也可以直接传入带时间单位的 SimArray。速度有物理单位时，时间会换算为 Myr。速度是裸数组时，需按 SimArray 的原时间单位给出像素位移率。掩膜可在各帧间共用，也可以为每一帧单独传入配准的掩膜。

[时序算子](../pynbodyext/imaging/image/uflic.py) 以噪声为首帧。后续各帧按路径长度和种子年龄加权累积前向轨迹片段，对反馈纹理锐化并加入随机扰动，生成下一代种子。`step` 限制每个积分子步的像素位移，`lifetime` 按输出时间区间计数，改变输出间隔也会改变纹理。示例中 31 张中间速度图均来自线性插值，无法还原未采样的变化和单个粒子的三维轨迹。单独的磁场分量无法提供输运速度。

## 复用静态流线

把 [LICCache](../pynbodyext/imaging/image/_lic_cache.py) 传给数值函数或 `panel.lic("u", "v", method="fast", cache=cache)`。首次调用会记录流线坐标。后续可以更换噪声种子和对称卷积核，省去重新积分的开销。

```python
from pynbodyext.imaging.image import LICCache, line_integral_convolution

cache = LICCache(max_bytes=256 * 1024**2)
a = line_integral_convolution(u, v, method="fast", seed=274, cache=cache)
b = line_integral_convolution(u, v, method="fast", seed=275, kernel="box", cache=cache)
print(cache.hits, cache.misses, cache.nbytes)
cache.clear()
```

每个缓存保留一套几何信息。气流和磁场建议使用不同实例。预处理后的像素矢量场、有效区域、步数和步长必须匹配。缓存持有独立快照，可检测原地修改。经典 LIC、Enhanced LIC 和 OLIC 共用密集路径。Fast LIC 使用独立的长流线。FROLIC 要求种子位置也相同。UFLIC 追踪随时间变化的轨迹，不使用这个缓存。缓存不影响配方身份或操作记录。

默认上限 256 MiB，包括矢量场快照在内的常驻缓冲区。640 × 480 的密集图每侧走 22 步时，约需 211 MiB。临时工作区与输出图像另计。新路径超出预算或所需原生符号缺失时，仍可正常出图，缓存不保留新路径。调用 `clear()` 释放缓冲区并重置计数。首次建立缓存可能增加耗时，因此仅在显式传入时启用。

## 原生加速

新版 Fast LIC 在 C++ 中将随机排列映射到有效像素，筛选种子、分批、沿长流线积分与卷积、顺序累加并归一化整张图。NumPy 提供随机输入。只有批处理内核的旧扩展仍可使用 Python 调度。

Fast LIC 记录每条流线的起始网格和后续网格位移。每个可达采样点占 17 字节，其中两个双精度插值分数占 16 字节，位移和舍入标记共占 1 字节。计划还保存每个像素命中权重之和（8 字节）、线段信息和可选的归约掩码。矢量场快照计入同一预算。第二次调用后可检查 `cache.nbytes` 和 `cache.hits`。超过 2²⁹ 个像素的探测器仍可绘制，但不记录该计划。

原生内核将种子序列中相邻的 64 条流线分成一组，让写入位置更集中。启用 OpenMP 时，命中足够密集的大批次还会为每个候选位置记录两位分区信息，末组按整组分配。回放时最多由四个线程分别累加互不重叠的像素区域。无论线程数多少，每个像素的累加顺序都相同。小批次和大量流线提前终止的批次采用串行归约。首次绘制需要建立掩码，实际收益取决于同一矢量场的复用次数。

支持 SSE2 的构建在追踪时同时插值两个矢量分量，回放时成对插值噪声采样点。末尾单点或坐标恰好落在网格线上时使用标量读取，避免访问零权重的越界邻点或掩膜区域。其他构建用标量完成相同的两级插值。公开接口和像素贡献的累加顺序保持不变。

六种方法都会自动使用可选 [C++17 扩展](../cpp/README.zh-CN.md)中已有的内核。扩展未安装或旧版缺少对应符号时，该项运算自动使用 NumPy 参考实现。数值函数、面板和 Post 的调用方式保持不变。调用返回前请保持输入数组不变。Python 准备速度、随机噪声和掩膜，C++ 借用这些缓冲区并返回新数组。

如果构建时启用了 OpenMP，可以在启动 Python 前设置 `OMP_NUM_THREADS` 比较线程数。经典 LIC、增强 LIC 的两次积分和 OLIC 按像素并行。Fast LIC 并行处理流线，按原顺序累加。FROLIC 串行绘制相互重叠的圆片。UFLIC 最多用四个线程，按固定顺序归并双线性散射的四个分量，保持反馈可复现。耗时取决于探测器大小、积分步数、种子密度和时间子步数。应固定随机种子和掩膜，在显示拉伸前比较数组。不同平台的浮点舍入差别可能影响长流线。

测量、像素处理与显示的分工见 [ADR-056](adr/0056-simulation-imaging-and-figures.zh-CN.md)。
