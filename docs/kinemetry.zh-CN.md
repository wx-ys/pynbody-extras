# 用 Kinemetry 拟合速度场椭圆

[English](kinemetry.md) · [ImageData](../pynbodyext/imaging/README.zh-CN.md) · [构建原生扩展](../cpp/README.zh-CN.md) · [设计决策](adr/0072-velocity-rings.zh-CN.md)

输入为二维**平均视向速度图**，约定退行为正。Kinemetry 分别测量每一圈的退行方向、
椭圆形状和速度谐波。`ProjectedKinematics` 给出整个孔径内速度梯度的无向位置角。
即使旋转方向反转，这条轴也可能保持不变。

## 从已采样的 IFU 图开始

下面生成一张含已知系统速度和倾斜旋转成分的速度图。处理真实 IFU 数据时，
将 `velocity`、`error` 和 `good` 换成配准到同一网格的数组，使用（行，列）顺序。
保留缺测掩膜。输入若为不规则天球位置列表，先按观测特性将其网格化。

```python
import numpy as np
from pynbodyext.imaging.image import ImageData

y, x = np.indices((101, 121)) - np.array([50, 60])[:, None, None]
x, y = x / 4, y / 4
velocity = 35 + 160 * x / np.sqrt(1 + x**2 + (y / 0.65)**2)
error = np.full_like(velocity, 3.0)
good = np.isfinite(velocity) & (error > 0)
good[22:25, 55:62] = False

image = ImageData(
    velocity, units="km/s",
    extent=(-15.125, 15.125, -12.625, 12.625),
    x_units="arcsec", y_units="arcsec",
)
fit = image.kinemetry([2.5, 4, 6, 8, 10], mask=good, error=error, min_k1=10)
usable = fit.valid & ~fit.q_at_bound
for ring in fit[usable]:
    print(ring.sma, ring.pa_deg, ring.q, ring.k1, ring.k5_over_k1)
```

- `extent` 给出**像素边界**。省略边界时首个像素中心是 (0.5, 0.5)。
  宽度不等的像素用递增的 `x_edges` 和 `y_edges`。等间距坐标轴可通过 `extent` 反向。
  拟合前请将 WCS 转成相互正交、单位相容的坐标轴。
- 默认固定中心为图像中点。`x0`、`y0` 和纯数值 `sma` 都以 **x 轴单位**表示，
  也可用带相容单位的单个 SimArray 给出半长轴。省略 `sma` 时从 j = 1 起，
  按 `(j + 1.1**j) * pixel` 取样到较短边跨度的一半。pixel 取两轴像素宽度中位数的较小值。
  实际分析请选仪器能分辨的半径。
- 掩膜为真表示**纳入**该像素。若真值代表坏像素，应先取反。
  类型化的分箱数组会按轴调整方向。输入的辅助图应已配准。
  双线性插值所需的四个邻点只要有一个速度非有限，或者所给误差缺失、非正、非有限，
  就排除这个采样点。省略 `error` 时等权拟合。误差应为平均速度的 1σ 不确定度，
  恒星速度弥散是另一种物理量。

对 [MaNGA DAP MAPS 文件](https://sdss-mangadap.readthedocs.io/en/latest/datamodel.html)，
使用 `STELLAR_VEL`，将 `STELLAR_VEL_IVAR` 的正值用 `1 / np.sqrt(ivar)` 换成标准差。
保守的选择要求 `STELLAR_VEL_MASK == 0` 且逆方差为正，同时检查整张图的质量标志。
用 `SPX_SKYCOO` 核对像素尺度、方向和相对星系中心的偏移。
当同一恒星运动学测量填入多个像素时，除 `error` 外再传入 `error_bins=hdus["BINID"].data[1]`。
每个非负标签对应一个独立误差来源，覆盖范围以外用 −1。标签不会改变分箱。
角向采样点数可能超过独立分箱数。

## 从粒子开始

先选定示踪粒子、确定中心和观测方向。用 x 和 y 分箱时视向速度为 vz。
在解读累积自旋前减去整体运动。每圈拟合出的 A0 不会改变
`ProjectedKinematics` 使用的速度图。

```python
import numpy as np
from pynbodyext.calculate import Bin1D, Pipeline, ProjectionImage
from pynbodyext.properties import ProjectedKinematics

sky = Bin1D("x", -16, 16, 128) @ Bin1D("y", -16, 16, 128)
radii = np.arange(1.0, 14.1, 0.5)
motion = ProjectedKinematics(sky, apertures=radii, axis_ratio=0.65, pa_deg=0)
analysis = Pipeline({
    "maps": motion,
    "rings": motion.image().kinemetry(radii, min_k1=10),
})
out = analysis(stars)
spin = out["maps"]["apertures"]["lambda_r"]
profile = out["rings"]
velocity_image = ProjectionImage("velocity").apply(out["maps"])
```

这里累积孔径的形状固定，速度椭圆的形状自由。`motion.image()` 选取速度并保留物理像素边界。
投影原始数组按 (nx, ny) 存储，图像适配器返回 (ny, nx)。
用 `ProjectionImage` 可在已有结果上尝试不同的拟合设置，无需重新投影粒子。
只需质量加权速度剖面时可用 `sky["los_velocity"].image.kinemetry(radii)(stars)`。

要计入视宁度，先混合通量和速度矩。下面的高斯核标准差为 1.2 像素。
测量得到的 `KinematicsResult` 还支持 `image("dispersion")` 和 `image("v_rms")`。

```python
dy, dx = np.indices((9, 9)) - 4
psf = np.exp(-(dx**2 + dy**2) / (2 * 1.2**2))
blurred = sky.kinematics(psf=psf, apertures=radii, axis_ratio=0.65)(stars)
seeing_profile = blurred.image().kinemetry(radii, min_k1=10)
```

## 解读径向剖面

角度从 +x 向 +y 递增。`pa_deg` 为 [0, 360) 内的退行侧方向。
若 +x 指东、+y 指北，天文学中从北向东量取的位置角可用 `(90 - fit.pa_deg) % 360`。
使用前请核对探测器方向。以测量可靠的一圈为参考，可以跨过零度边界追踪扭转。
有向差保留旋转反转。与无向速度梯度轴比较时设 `directed=False`。

```python
if usable.any():
    reference = fit[usable].get_closest(8)
    turn = fit.pa_offset_deg(reference.pa_deg)
    print(turn[usable])
    psi = np.linspace(0, 2 * np.pi, 181)
    residual = reference.model(psi) - reference.model(psi, circular=True)
```

在 Matplotlib 坐标轴 `ax` 上按图像原有坐标画图，再用
`fit[usable].plot(ax, color="white")` 叠加椭圆。数值拟合无需创建画布。
可按行号、切片、布尔选择或列名访问结果。
与等光度线接口一致，`fit.get_closest(8, valid_only=True)` 会跳过失败的行，
但仍保留有效且接近轴比边界的拟合。

| 量 | 含义 |
| --- | --- |
| `q` | 运动学椭圆短长轴比。仅凭速度场不一定能唯一确定倾角。 |
| `axis_pa_deg`、`a0`、`a1`、`b1`、`a3`、`b3`、`a5`、`b5` | 参考角、常数项和有符号的正弦、余弦系数。自由参考轴在 [0, 180) 内。B1 为负时退行侧与参考轴相差 180°。 |
| `k1`、`k3`、`k5` | 振幅 sqrt(A² + B²)，单位随输入速度。k1 较小时方向和比值易受扰动。 |
| `k5_over_k1`、`rms` | 五阶与一阶振幅之比，以及相对完整模型的非加权残差均方根。 |
| `k1_err`、`k5_err`、`k5_over_k1_err` | 固定几何、假定各像素或各标签对应的分箱误差独立时的一阶传播误差。未提供误差图时记为缺失。 |
| `coverage`、`ndata`、`nflag`、`niter` | 有效采样比例、有效点数、排除点数和细化迭代次数。 |
| `valid`、`q_at_bound` | 停止码为 0 或 4 时有效。自由拟合的 q 距任一搜索边界不超过 2 × 10⁻⁸ 时会标记，仍保留原拟合值。即使有效，也应复查这些结果。 |

所有请求的半径按顺序保留。停止码 1、2、3 分别表示覆盖率不足、达到迭代上限、
采样方程奇异。4 表示已指定两个几何参数。5 表示刚体旋转下 q 无法约束。
6 表示振幅不高于速度单位下的 `min_k1` 或数值下限，此时隐藏退行方向和 k5/k1。
默认物理下限为零，请按噪声水平调整。多个已分辨半径上出现方向反转且旋转振幅有低谷时，
可进一步检验反旋核心模型。还需检查中心、掩膜、视宁度和 k5 本身，单个高比值无法确定物理成分数目。

## 拟合与回放

原生求解器按偏近点角 ψ 等间距采样，旋转前坐标为 (a cos ψ, aq sin ψ)。
利用常数项和一、三阶谐波，最小化 A1、A3 和 B3 的向量范数。
每个半径独立做网格搜索和有界局部细化。对采样完整的环，求解器可以从多个初始形状出发，
比较反旋过渡区附近的几个局部极小值。速度场仍可能有多种合理的物理解释。
指定 `q` 或 `pa_deg` 可固定其中一个参数，
同时指定就跳过搜索。自由轴比的默认范围是 `q_bounds=(0.2, 1.0)`。
最后对拟合出的椭圆检查覆盖率，默认下限为 0.75。最终拟合加入五阶谐波。
默认每圈 32–4096 点，可用 12 到 65536 之间的偶数 `n_samples` 指定点数。

有误差图时，以每个插值点方差的倒数加权。将振幅相对于数据的导数投回探测器，
计入采样点间共用的像素和 k1、k5 的协方差。传入 `error_bins` 后，
在单点插值及跨采样点传播误差时，均先合并每个分箱的贡献再求方差。
拟合使用单点的边际权重，重复采样仍可能让某个分箱的影响偏大。
必要时用多次独立模拟评估几何变化和分箱间剩余的相关性，包括 PSF 效应。

```python
from pynbodyext.calculate import CalculatorBase, Kinemetry

op = Kinemetry([2.5, 4, 6, 8, 10], mask=good, error=error, min_k1=10)
measured = op.apply(image)
recipe = motion.image().kinemetry([2, 4, 6])
replayed = CalculatorBase.from_key(recipe.signature_key)
```

ImagePost 会冻结输入数组。若掩膜或误差图较大，保存配方时一并保留签名所需的数组。
已测量的环和剖面可通过可移植值编解码器恢复，读取时无需原生求解器。

## 参考资料和验证

独立实现基于 [Krajnović 等（2006）第 3–4 节](https://doi.org/10.1111/j.1365-2966.2005.09902.x)
的固定中心奇数阶速度矩方法。另参见[作者发布页](https://www.aip.de/en/members/davor-krajnovic/kinemetry/)
和 [GitHub 实例](https://github.com/bderieg/kinemetry_ETG_disks/blob/c621391109ddacc7a8a3cfa450c74db0877aa938/main.py#L320-L398)。
运行 `uv run --no-sync python benchmarks/compare/kinemetry.py` 检查合成粒子投影与椭圆拟合。
加 `--stress` 可在带反旋核心的扭转盘上检验 2,916 圈。
有可信的本地 [MAGPI 版本](https://github.com/r-bagge/MAGPI_kinematics/blob/7bcba4391649b45131c63a92a0a3e154487ddde9/kinemetry.py#L667-L763)
时可加 `--reference-dir PATH`。脚本会统一角度约定。外部对照使用三角剖分插值，
采样也有差异，预期数值会略有不同。
