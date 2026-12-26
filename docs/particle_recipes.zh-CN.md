# 从粒子测量到二维图

[English](particle_recipes.md) · [快速开始](../README.zh-CN.md#快速开始) · [分析指南](README.zh-CN.md)

以下示例可在同一 Python 会话中依次运行。自适应分箱需要 [`image` 扩展](../README.zh-CN.md#安装)。
合成快照包含恒星、气体和暗物质，采用相同的粒子质量和固定平滑长度，只用来演示接口。
换用真实快照时，请先处理周期边界、选定星系中心、扣除系统速度并检查单位。
二维图沿 z 轴投影。若要正面观察星系盘，请先把盘面转到 xy 平面。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray

rng = np.random.default_rng(7)
sim = pynbody.new(star=4096, gas=4096, dm=4096)
sim["pos"] = SimArray(rng.normal(0, 8, (len(sim), 3)), "kpc")
sim["vel"] = SimArray(rng.normal(0, 80, (len(sim), 3)), "km s^-1")
sim["mass"] = SimArray(np.ones(len(sim)), "Msol")
sim["smooth"] = SimArray(np.full(len(sim), 1.2), "kpc")
```

## 球壳流率与粒子 ID

在已对准星系中心并扣除系统速度的快照上，可以测量气体通过球壳向外流动的速率。
下面还演示了如何按 ID 查找粒子。

```python
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import RadialMassFlux
from pynbodyext.util.arrays import match_ids

outflow = RadialMassFlux("9 kpc", "11 kpc", direction="outflow").filter(FamilyFilter("gas"))
rate = outflow(sim)  # Msol/yr
i, j = match_ids([42, 7, 18], [18, 99, 42, 18])
assert i.tolist() == [2, 0, 2] and j.tolist() == [0, 2, 3]
```

球壳包含内边界，排除外边界。流入为负，流出为正，默认的 `direction="net"` 将两者相加。
`match_ids` 要求参考 ID 唯一，按查询顺序返回两侧索引，保留重复查询并跳过缺失项。

[科学分析指南](README.zh-CN.md#按分析问题查找示例)收录气体输运、恒星反馈、盘动力学、
观测量、星系样本与大规模模拟的示例。[测量索引](../pynbodyext/properties/README.zh-CN.md)
列出每种物理量的公开接口和源文件。

## 星系结构与演化

以原点为中心，同时测量全部恒星的转动惯量张量和主轴。如需限定孔径，先将粒子族筛选与空间筛选组合。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import InertiaTensor, PrincipalAxes

tensor = InertiaTensor().filter(FamilyFilter("star"))
shape = Pipeline({"I": tensor, "frame": PrincipalAxes(source=tensor)})
result = shape(sim)
moments, axes = result["frame"]
```

每颗粒子对当前原点的惯量贡献为 `m (|r|² Id − r rᵀ)`。
`result["I"]` 和按升序排列的主惯量均以 M☉ kpc² 为单位。
列向量 `axes[:, i]` 对应 `moments[i]`。主轴构成右手标准正交基，
轴的正负号可变，重根对应子空间内的方向不唯一。若需临时平移中心，请将变换施加到整个 Pipeline。

在分割后的星系图像上，默认输入每像素的线性通量。输入面亮度时，
两个方法都可传入 `surface_brightness=True`，按像素面积积分。

```python
import numpy as np
from pynbodyext.imaging.image import ImageData

image = ImageData(np.array([[1, 0], [0, 3]]))
segment = np.ones(image.shape, dtype=bool)
stats = image.process.morphology
print(stats.gini(mask=segment), stats.m20(mask=segment))  # 0.83333, -0.60206
```

掩码为 True 且数值有限的像素参与测量。Gini 使用通量绝对值，至少需要两个像素。
M20 要求通量非负，使用单位相容的像素中心坐标计算二阶矩。
从最亮像素开始按整像素累加，达到总通量的 20% 时纳入所有同亮度像素。
总通量为零时无法测量，总二阶矩为零时 M20 无定义。

运行[四粒子示例](../examples/compare_galaxies.py)，可以[按红移比较两条时间轴](database.zh-CN.md#按红移比较两条时间轴)、
设置每批粒子数预算并绘制 SubLink 并合树。

## 径向剖面与二维分箱

用 `Bin1D` 测量剖面，用 `@` 组合多根轴生成地图。粒子统计写作
`字段[.变换...].统计量[@权重]`。例如，`vz.abs.mean@mass` 表示每个箱内
|vz| 的质量加权平均值。已注册的量可以直接按名称读取，例如 `count`。

```python
from pynbodyext.calculate import Bin1D
from pynbodyext.filters import FamilyFilter, Sphere

# 将 30 kpc 内的粒子沿半径分成 20 个等粒子数的箱。
r = Bin1D("r", vmin="0 kpc", vmax="30 kpc", nbins=20, mode="equaln")
profile = r(sim)

profile["count"]              # 每个箱内的粒子数
profile["vz.mean"]            # 视向速度的算术平均值
profile["vz.abs.mean@mass"]   # 先变换 |vz|，再做质量加权平均
profile["vz.sum@mass"]        # 视线方向动量
profile["vz.disp@mass"]       # 质量加权总体速度弥散
profile["enclosed_mass"]      # 累积至各壳层的包围质量
profile["mass.sum"].plot()
(profile["mass.sum"] / profile["count"]).plot()  # 运算后仍能按分箱绘图

profile.star                  # 沿用原分箱，只取恒星粒子
profile[Sphere("30 kpc") & FamilyFilter("star")]  # 沿用原分箱，取一个子集

# 两条轴生成二维图，每个网格单元返回一个值
bins2d = (Bin1D("x", vmin="-30 kpc", vmax="30 kpc", nbins=128, alias="x")
          @ Bin1D("y", vmin="-30 kpc", vmax="30 kpc", nbins=128, alias="y"))(sim)
```

固定分箱边界可传入 `edges=`，或同时指定 `lows=` 和 `highs=`。
用 `profile.stat.keys()` 查看统计量名称示例，用
`profile.queries.describe("vz.disp@mass")` 检查查询定义。
加权求和的单位是字段单位乘以权重单位。均值和弥散保留变换后的字段单位，
方差的单位为其平方，偏度无量纲。对照粒子和相机测量前，请先了解
[分位数约定](../pynbodyext/calculate/bins/README.zh-CN.md#比较加权分布)。
一维 `enclosed_mass` 累积时，空壳贡献为零，空壳自身的 `mass.sum` 仍为 NaN。
有粒子的壳层若含无效质量，异常值会继续传播。

变换先作用于每个粒子的数值。`abs` 保留单位，`square` 和 `sqrt` 沿用 pynbody 的单位运算。
`log` 和 `log10` 以当前输入单位的一个单位量为基准，结果无量纲。跨快照比较对数时，
应先将输入字段换算到相同单位。

## SPH 平滑图

要用粒子的核函数平滑稀疏地图，可以对 `sph_render` 使用相同的查询。

```python
bins2d.sph_render["mass.sum"]         # 每个网格单元的质量，核平滑，单位相同
bins2d.s.sph_render["count"]          # 恒星的核加权计数，可为小数
bins2d.sph_render["vz.abs.mean@mass"] # 先变换 |vz|，再做质量加权平均
bins2d.sph_render["vz.median"]        # 分位数：核覆盖该单元的所有粒子
bins2d.sph_render["mass.sum.density"] # 派生密度，先平滑再求比值
bins2d.sph_render["gas_fraction"]     # 声明 allow_sph=True 的派生属性
```

使用两个或三个不同的空间轴，各轴等间距。默认在网格中心采样核函数。
用 `bins2d.sph_render.query("vz.mean@mass", "vz.disp@mass")` 批量计算可复用邻居。
为了和历史结果对照，可显式选择 `bins2d.sph_render(sampling="pynbody")`，
按 pynbody 的像素分配方式计算计数、求和、均值和均方根。

每个粒子都需要平滑长度。多个粒子族没有统一的平滑长度字段时，
可用 `bins2d.sph_render(smooth="kdtree")`。同一视图还可配置
`kernel`、`smooth_floor` 和 `wrap`。分箱结果会缓存不同配置的视图及其测量结果。

## 图像后处理与可视化

二维分箱的每个查询都可以生成图像。`bins2d["mass.sum"].image` 返回的 `ImageData`
包含数值、分箱边界、单位和标签。`image.display.*` 负责显示，`image.process.*` 负责处理。

```python
from pynbodyext.plot import image

bins2d.imshow("mass.sum", log=True, colorbar=True)           # 绘制分箱质量图

mass = bins2d["mass.sum"].image
smoothed = mass.process.smooth.gaussian(fwhm=1.0)            # NaN 感知，fwhm 使用轴单位
observed = smoothed.process.psf.convolve(fwhm=3.0)           # 模拟点扩散函数的影响
detected = observed.process.noise.poisson(exposure=0.05, rng=1)       # 固定随机种子，可设置掩膜
restored = observed.process.psf.wiener(image.gaussian_psf(fwhm=3.0))  # 维纳反卷积估计

velocity = bins2d["vz.mean"].image                           # 速度图
binned = velocity.process.adaptive.bin(bins2d["mass.sum"], target_nbins=200)
binned.display.imshow(cmap="sauron", symmetric=True, colorbar="bottom")
velocity.display.contour(levels=[-100, 0, 100], colors="w")  # 叠加在同一坐标轴上

gas, dm = bins2d.gas["mass.sum"].image, bins2d.dm["mass.sum"].image   # 在一幅图中拼接两张地图
gas.process.compose.imshow(
    dm, style=image.MapStyle(cmap="inferno", stretch="log"), other_style=image.MapStyle(cmap="cividis")
)
```

高斯平滑等处理操作会返回新的 `ImageData`，并在 `.ops` 中记录处理过程。显示方法负责绘图。
普通数组也可以使用 `gaussian_smooth` 和 `compose_maps` 等函数。
通过 `mask1, mask2 = gas.process.compose.masks()` 可以取得拼接用的两张掩膜。

用 `image.cmaps.ColorScheme` [统一配色并查询来源](plot_colors.zh-CN.md)。
密度图可用 `arepo_cubehelix`，速度图可用 Cappellari 与 Emsellem 设计的
`sauron` 并设置对称范围，完整周期的角度可用 `twilight_shifted`。
自适应分箱和 `cmyt.*` 色图需要安装 `image` 可选依赖。
