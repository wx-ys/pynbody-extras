# 拟合投影光度和质量分布

[English](photometric_decomposition.md) · [可运行示例](../examples/photometric_decomposition.py) · [方法选择与文献](adr/0084-photometric-decomposition.zh-CN.md) · [检出校准与区间](photometric_calibration.zh-CN.md)

用 `fit` 拟合已测量的图像，用 `render` 产生对应的预测图。先在相同像素上比较少量
候选模型。下面的例子叠加两个成分，卷积 PSF，加入已知背景，再抽样高斯噪声。
注入的核球光度占比为 0.25。

```python
import numpy as np
from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import compare, fit, recover, render

detector = ImageData(np.zeros((49, 57)))
psf = gaussian_psf(fwhm=2.2)
truth = {
    "bulge": dict(profile="sersic", re=2.2, n=2.4, q=0.82, pa=11, flux=1500),
    "disk": dict(profile="exponential", h=6, q=0.58, pa=32, flux=4500),
}
expected = render(detector, truth, psf=psf, order=8, background=2.0)
data = expected.with_data(expected.data + np.random.default_rng(11).normal(0, 0.2, expected.shape))
options = dict(psf=psf, background=2.0, variance=0.2**2)
one = fit(data, "sersic", **options)
two = fit(data, "bulge+disk", starts=2, seed=4, **options)
if one.success and two.success:
    print(compare(one, two))
    print(two.ratios["B/T"], two.band.ratio_stderr["B/T"], two.flags)
```

把 `two.residual.data` 与 `two.model.data`、`two.components` 中的各分量放在一起看。
旋臂、尘埃带或邻近天体都可能影响拟合。光度模型中标为棒的成分描述一种投影形状。
研究[动力学归属](stellar_decomposition.zh-CN.md)还需速度、引力势和粒子身份。

若[恒星投影观测](stellar_maps.zh-CN.md)包含相应的场，可直接使用
`obs.image("total.mass").post.decompose(model="bulge+disk")`。对
`total.surface_density` 做同一测量会自动考虑像素面积。线性光度使用
`total.luminosity`。先拟合总图，再解读按成员筛选的图。运动学质量收支和外推的
光度占比采用不同的选择与分母。

## 准备探测器数据

输入按 `[y, x]` 排列的线性 [ImageData](../pynbodyext/imaging/README.zh-CN.md)。
带类型的二维分箱通过图像视图完成方向转换。普通掩膜数组采用图像顺序，带类型的掩膜
和附加场只转向一次，并检查边界和单位。True 表示纳入测量。数据或方差非有限时剔除该
像素。保留的方差必须为正。

[分箱质量求和](../pynbodyext/calculate/bins/README.zh-CN.md)默认在空箱留下 NaN，
这些像素不约束拟合。若已确认模拟完整覆盖该像素，且选择范围内确实没有质量，
可用 `image.with_data(np.where(known_empty, 0, image.data))` 只将已核实的空箱置零，
再拟合这张图。缺失覆盖和无效测量仍应屏蔽。比较候选模型时保持同一处理约定。

对标定后的观测，准备切平面图像、像素边界、匹配的探测器 PSF、质量标志和方差图。
例如 `pixels` 可以来自减过天空的 FITS 通量图。保留有效负值，逆方差只转换一次。
下例中东向朝左。

```python
ny, nx = pixels.shape
hx, hy = nx * arcsec_per_pixel / 2, ny * arcsec_per_pixel / 2
image = ImageData(pixels, extent=(hx, -hx, -hy, hy), x_units="arcsec", y_units="arcsec")
good = quality_ok & np.isfinite(ivar) & (ivar > 0)
var = np.divide(1.0, ivar, out=np.full(ivar.shape, np.nan), where=good)
fit_r = fit(image, "bulge+disk", mask=good, variance=var, psf=kernel, sky=True, starts=3)
```

把标定单位和零点随观测保留。坐标投影、配准、增益、邻源处理及 PSF 估计由调用者
负责。使用上色、对数拉伸、转换星等或反卷积之前的线性分波段图。重采样的叠加图
可能有像素噪声相关性，只用对角方差可能低估部分不确定性。

| 输入 | 建议设置 | 含义 |
| --- | --- | --- |
| 像素内的粒子质量 | 无单位时指定 `kind="mass"` | 默认拟合线性残差，亮中心往往影响较大。 |
| 质量面密度 | `surface_brightness=True`，坐标轴用长度单位 | 拟合像素均值。积分单位为图像单位乘公共长度单位的平方。 |
| 大动态范围 | `objective="asinh", softening=s` | 对 `asinh(value/s)` 作差，报告图像单位下的正尺度 `s`。 |
| 独立高斯误差 | `variance=var` | 残差平方按已知方差的倒数加权后求和。 |
| 相关高斯误差 | `covariance=C` 或 `noise_power=P` | 使用[有效像素的固定协方差](photometric_calibration.zh-CN.md)，波段相互独立。 |
| 原始光子或电子计数 | `objective="poisson", background=expected_sky` | 像素为非负整数，期望计数中包括天空。不能给方差图或面密度。 |

`kind="auto"` 按量纲识别质量和质量面密度，其他图像按光度处理。带单位的质量面密度
需要长度坐标。其他面亮度测量请显式指定 `surface_brightness=True`。默认目标为线性
最小二乘，给定方差、协方差或噪声功率谱后自动采用高斯似然。对原始计数显式指定泊松似然。设预测为
$m$，观测为 $d$，带符号偏差残差的平方是 $2[m-d+d\log(d/m)]$。零计数
贡献 $2m$。正计数遇到零期望时拟合无效。

## 选择成分与约束

可以从 `"sersic"`、`"disk"`、`"bulge+disk"` 或 `"bulge+disk+bar"` 开始，也可直接
使用单个径向轮廓名。预设模型默认共用中心。命名字典中的各成分默认有独立中心，
给定的数值是自由参数的初值。`fixed` 固定取值，`bounds` 与原定义域取交集，
`ties` 把兼容量关联到同一个独立参数。各波段通量保持独立。

```python
model = {
    "bulge": dict(profile="sersic", n=2, re=2),
    "disk": dict(profile="broken_exponential", h=6, h_outer=3, rb=12, width=1),
    "bar": dict(profile="ferrers", a=8, q=0.35, pa=70, boxiness=0.4),
    "ring": dict(profile="ring", r0=9, sigma=1.5, role="other"),
}
settings = dict(shared_center=True, fixed={"bar.alpha": 1.5},
                bounds={"bulge.n": (0.5, 6), "bar.q": (0.1, 0.65)},
                ties={"ring.pa": "disk.pa", "ring.q": "disk.q"})
```

`bulge`、`disk`、`bar` 三个名字自动指定对应的角色。使用其他名字时可用 `role`
明确指定归属。标为 `other` 的核点源和环等也计入分母。

`x0`、`y0` 和大小的裸数值均采用 x 轴单位，包括 y 轴单位不同或反向的情形。
无显式边界时像素中心为 0.5、1.5 等。在此网格上，一基像素中心坐标需减去 0.5，
也可传入 `extent=(0.5, nx+0.5, 0.5, ny+0.5)` 保留一基中心坐标。轴比 `q=b/a` 的范围是 0.01 到 1。
`pa` 从正 x 轴向正 y 轴计量，单位为度。可以传入 `"500 pc"` 或 `"30 deg"`
等兼容量。用[等光度线](isophotes.zh-CN.md)给出初值时，选择有效环，把角度从弧度转为度。

```python
ring = image.fit_isophotes([4, 6, 8], sma0=6).get_closest(6, valid_only=True)
disk = dict(profile="exponential", x0=ring.x0, y0=ring.y0, q=1-ring.eps,
            pa=float(np.degrees(ring.pa)))
result = fit(image, {"disk": disk}, mask=good, variance=var, psf=kernel)
```

只有可选的等光度线步骤需要本地编译扩展。`background` 在卷积后加入已知的有限标量
或已配准的图。`sky=True` 额外拟合常量，计数情形约束其非负。`sky="plane"` 在
两端像素中心的中点定义截距，另拟合 `sky.dx` 和 `sky.dy`，斜率单位为数据单位除以
公共坐标单位。泊松计数只允许拟合常量背景。

## 面亮度轮廓及采样

把相对中心的偏移转到主轴坐标系，短轴坐标除以 `q`，在此平面默认用欧氏范数定义半径。
给出 `boxiness=c` 时拟合 $p=2+c$ 阶广义范数，$p$ 在 1 到 8 之间。正值使轮廓
方盒化，负值使轴端更尖。设置固定的 `fourier=[(m, amplitude, phase_degrees), ...]`
可把半径乘以 $1+\sum_m A_m\cos[m(\theta-\phi_m)]$。极角在缩放后的坐标中计算。
阶数范围为 1 到 64，要求 $\sum|A_m|<0.95$。

| `profile` | 忽略整体归一化的径向形状 |
| --- | --- |
| `sersic` | $\exp[-b_n(r/r_e)^{1/n}]$。`re` 对应相似等值线内的半总通量，$b_n$ 满足 $P(2n,b_n)=1/2$。 |
| `exponential` | $\exp(-r/h)$，`h` 是盘标长。 |
| `broken_exponential` | $\exp(-r/h)[1+\exp((r-r_b)/w)]^{w(1/h-1/h_o)}$。`rb` 为折断半径，`width` 对应 $w$，`h_outer` 对应 $h_o$。 |
| `core_sersic` | $[1+(r_b/r)^\alpha]^{\gamma/\alpha}\exp[-b_n((r^\alpha+r_b^\alpha)/r_e^\alpha)^{1/(\alpha n)}]$。`re` 和 `n` 描述外部轮廓的外推，`gamma` 为内部斜率，`alpha` 控制过渡锐度。 |
| `ferrers`、`lens` | $[\max(0,1-(r/a)^2)]^\alpha$。`a` 为边界，透镜固定指数为 1。 |
| `gaussian`、`ring` | $\exp[-(r-r_0)^2/(2\sigma^2)]$，`sigma` 为径向宽度。高斯固定 `r0` 为零。 |
| `point` | 在亚像素中心双线性分配通量，再应用探测器核。没有内禀形状参数。 |

普通椭圆轮廓 $I(r)$ 除以 $2\pi q\int_0^\infty rI(r)\,dr$ 得到单位总通量。
形变轮廓将 $2\pi$ 换为缩放平面内单位等值线所围面积的两倍。有限视场外的通量
不会分摊回图内。拟合时正的长度尺度限制在最小像素宽度的 0.02 倍至短边跨度的
10 倍之间。`n` 范围为 0.2 到 12，核心 `gamma` 为 0 到 1.9，核心 `alpha` 为
0.3 到 30，Ferrers `alpha` 为 0.05 到 12。

建议先用 `order=2`，再提高阶数检查收敛，最高 16 阶。普通高斯沿可良好分辨的轴
做条件积分，复用相邻像素的边界概率。粗网格上采用角点累计概率，在相减容易抵消
信号的暗弱翼部改用条件积分。陡峭源采用像素边界的带符号扇区积分。
对形变半径 $r'=w(\theta)r$，射线上的累计通量正比于 $F(wr)/w^2$，自适应角积分
包含面积变化。其他像素用张量积求积，在中心、环和窄轴附近加密。折断盘和核心
轮廓用同一套对数半径积分得到归一化及累计通量。自定义轮廓中心用分级三角形积分。
极端谐波及快速变化的径向律可能耗尽局部求积预算，需用更细的探测器及独立孔径积分复核。

提供按探测器顺序排列、两维均为奇数的非负核。每个波段单独归一化。卷积要求各轴
自身等间距。PSF 应符合预期的采样约定。点源插值近似已采样响应的亚像素偏移。

对较窄或欠采样的响应，可提供真正更细的核。例如探测器上 FWHM 为 1.25 像素的
高斯 PSF，沿各轴细分四倍时传入 `psf=gaussian_psf(fwhm=5), psf_oversample=4`。
在包含外围留白的整幅细网格上积分源轮廓，卷积后每 4×4 格求和。面密度使用原始
探测器像素面积。背景、掩膜和方差仍按原图提供。联合拟合可用
`psf_oversample={"g": 4, "i": 1}` 和各自匹配的核。仅在同一采样倍率下共享源积分。
计算开销随细网格面积增加。已包含探测器像素积分的有效响应应保留原采样。插值
粗采样的核无法恢复丢失的信息。空间变化的 PSF 仍需另行处理。

提高 `order` 可加密**源轮廓的积分**，PSF 的采样密度保持不变。核对采样影响时，
提供独立标定的响应并检查参数变化。使用 `compare` 时响应必须一致。

对非负探测器模型，PSF 操作核对支撑域重叠，并对容易受 FFT 相消影响的暗弱像素直接求和，区分非零翼部与
有限支撑域外的空像素。低于浮点表示范围的值仍可能下溢。

## 检查误差及比较模型

- `two.names` 给出 `covariance` 和 `correlation` 的独立参数顺序。`params` 和
  `stderr` 包含别名，固定值误差为零。完整雅可比矩阵包含变量投影消去的各个通量。
  计数使用期望 Fisher 信息，线性和 asinh 目标根据残差估计局部尺度。
- 查看 `success`、`flags`、`rank`、`condition`、`unidentified`、`at_bound`
  和 `band.component_flags`。奇异拟合不提供协方差。触及边界的参数和未收敛
  拟合的误差不可用。`weak_flux` 表示似然拟合中通量小于局部标准误的两倍。
- `band.coverage` 表示每个单位通量源落在有效像素上的比例，已计入 PSF 损失。
  `edge_outside_frame` 表示折断、环或截断在标称长轴方向上至少有一个内禀端点
  落在探测器之外。接近圆形且延展的 Ferrers 成分可以代替盘，需核查其几何并
  尝试显式边界。
- `trials` 保存全部起点及各自的外推占比 `ratios`。优先选取已收敛解中目标值
  最小的一个。`start_scatter` 报告收敛且数值有定义的结果间的样本标准差，含占比。
  共享位置角的成分中只要有一个含奇次谐波，就按整周处理。三成分预设预检八个棒方向。
  多峰后验无法单靠起点散布或线性化协方差描述。
- `band.flux` 与 `ratios` 外推成分总量。`aperture_flux` 和 `aperture_ratios`
  在 `aperture` 内对卷积后的模型测量，默认包括整图以及被掩像素。若孔径也要剔除
  被掩像素，将相同的布尔选择同时传给两个参数。`aperture_ratio_stderr` 传播几何
  变化的影响。未定义的比值和误差用 NaN 表示。
- `compare(a,b)` 返回候选减参考，核对数据、有效像素、响应、单位、已知背景、
  积分阶数和目标。只有高斯和泊松拟合报告对数似然、AIC 和 BIC，计入所有独立的
  通量与天空参数。各波段合计纳入 $n$ 个像素且有 $k$ 个自由参数时，若 $n>k+1$，
  `aicc` 在 AIC 上加 $2k(k+1)/(n-k-1)$，否则为 `None`。两边都有定义时才给出
  `delta_aicc`。这一常规回归修正用于非线性和计数模型时仅供参考。参数边界、
  奇异解和像素相关性都可能影响排序。对质量图，可用 `mask` 留出空间小块验证预测。

报告检出之前，应[用独立样本校准](photometric_calibration.zh-CN.md)，对每份对照和注入
重新执行完整的搜索。可用 `bootstrap` 求条件重拟合区间。需要半解析投影雅可比时
指定 `backend="projected_jacobian"`，先核对[精度与计时](../benchmarks/photometric_validation.zh-CN.md)。

对于计数率或数字化读数，先核对曝光、增益、零偏和天空的约定。只有实际测量量
为整数计数时才使用相应的泊松模型。重采样通量图取整无法得到独立计数。有显著
读出噪声时，在高信噪比条件下使用已标定方差，或直接提供相应的残差函数。

## 联合波段、存储和实验

`fit({"g": g, "i": i}, "bulge+disk", psf=kernels, variance=variances)` 也支持
`MultibandImage` 输入。可以给出统一配置，也可用包含全部波段名的字典。初值可写为
`flux={"g": 1200, "i": 2400}`，可分别约束 `bulge.flux@g` 和 `bulge.flux@i`。
按字母排序第一幅图决定公共长度单位。全部图像必须具有相同的物理像素边界。
用 `result.bands["i"]` 查看单波段结果，用 `result.summary()` 构建星表行。
若参数名与诊断列重名，`summary()` 会抛出 `ValueError`。可分别读取 `result.params` 和 `result.bands` 来保留两个值。
形态随波长变化时，共用几何可能引入偏差。

```python
from pynbodyext.calculate import Bin1D, CalculatorBase, JointPhotometry, Pipeline, ValueCodec

grid = Bin1D("x", -12, 12, 64) @ Bin1D("y", -12, 12, 64)
mass = grid["mass.sum"].image
job = mass.decompose("bulge+disk", kind="mass", starts=2, seed=4)
replayed = CalculatorBase.from_key(job.signature_key)
bands = Pipeline({"g": grid["g_flux.sum"].image, "i": grid["i_flux.sum"].image})
joint = JointPhotometry("bulge+disk")(bands)
codec = ValueCodec(portable_only=True)
restored = codec.decode(codec.encode(two))
```

在已选定的恒星和投影上执行质量测量。命名流水线假设存在两个线性光度场。
已有图像可直接调用 `image.post.decompose(model="disk")`。对已登记对象执行
`table = db.study(objects=objects, calculations={"structure": job}).run()`，用
`table.cell(obj, "structure").value.summary()` 读取结果。见[研究存储测试](../tests/test_photometry_workflow.py)。
用 `restored.render()` 或 `joint_result.render("i")` 直接重绘已存储的预测，无需重新拟合。
重绘使用共享参考坐标及所选波段的通量、PSF 和天空。即使配准网格采用不同的长度单位，
返回的坐标轴和像素单位也与所选波段一致。使用自定义轮廓时提供原有的 `profiles`。

直接调用时，可用 `Profile(radial, parameters, moment)` 定义非负径向律和一阶径向矩，
通过 `profiles` 传入。自定义目标函数接收 `(model, data)`，对每个有效像素返回一个
残差。自定义后端在缩放后的自由坐标中接收 `(residual, x0, bounds=..., max_nfev=...)`，
返回具有 `x`、`success`、`message` 和 `nfev` 的结果。优化时自由中心改用相对探测器
中点的坐标，保存的参数、各次尝试的数值及边界仍使用原始坐标。可移植配方采用命名
配置，自定义代码由调用进程提供。

例如下面的幂律翼部在 $\beta>1$ 时总通量有限。提供解析径向矩可避免每次尝试都
积分到无穷远。

```python
from pynbodyext.imaging.photometry import Profile

wing = Profile(
    radial=lambda r, h, beta: (1 + (r / h) ** 2) ** (-beta),
    parameters={"h": (2.0, 0.1, 10.0), "beta": (2.5, 1.1, 6.0)},
    moment=lambda h, beta: h**2 / (2 * (beta - 1)),
)
profiles = {"power_wing": wing}
source = {"nucleus": {"profile": "power_wing", "q": 0.8, "pa": 22, "flux": 1000}}
custom_image = render(detector, source, psf=psf, profiles=profiles)
custom_fit = fit(custom_image, source, psf=psf, profiles=profiles, variance=1)
```

`recover(expected, {"one": "disk", "two": "bulge+disk"}, draws=16, seed=7, **options)`
在同一份噪声实现上成对拟合。`expected` 已包含背景和 PSF。用先前拟合的总模型可做
条件参数自助抽样。改变投影、PSF、深度及省略的成分，统计时将失败的试验保留在分母中。

检验点源选择偏差时，可对同一幅可分辨的宿主图做两份预测，只在其中一份加入已知的
中心点源。两组高斯恢复试验使用相同种子和噪声尺度。每对结果中，注入组拟合点源
通量减去对照组拟合点源通量，与注入量比较。再把已知宿主图作为背景，只拟合点源。
自由核球可以吸收紧致源信号，固定宿主的对照有助于单独评估这种退化。

在 `--sampling` 实验中，对 25 个亚像素位置的独立点源拟合中心和通量。无噪声
探测器像素由平移后的连续高斯独立积分得到。一次参考运行中，FWHM 为 1.25 像素时，
从原始核采样到每轴八倍采样，通量相对误差绝对值的中位数从 15.32% 降到 0.36%。
FWHM 为 2.5 像素时则从 6.56% 降到 0.12%。实测图中的噪声、背景、宿主结构和 PSF
误差可能超过这项插值误差。

运行[性能实验](../benchmarks/compare/photometric_decomposition.py)并传入
`--size 64 --repeats 3 --draws 16`，可比较求解时间、追踪到的内存峰值、
积分误差和 16 种恢复条件。一次参考运行中，128 次注入 B/T 为 0.25 的试验均由
BIC 选中双成分。128 次纯盘中 119 次两模型均收敛，均支持单盘，9 次无法比较。
把无法判定的情况分别算作全部未检出或全部检出，选择双成分的经验范围为 0–9/128
（0–7.03%），尚未计入样本量有限带来的不确定性。实验固定了盘的位置角、轴比和中心。`q=0.82`、FWHM 为 3.2 像素、每像素噪声
为 1.6 时，注入 B/T 为 0.25 的恢复结果第 16 至 84 百分位为 0.19 至 0.44。
这组受控试验无法确认巡天或模拟中各成分的物理身份。
