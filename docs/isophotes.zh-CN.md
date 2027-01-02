# 拟合椭圆等光度线

[English](isophotes.md) · [ImageData](../pynbodyext/imaging/README.zh-CN.md) · [编译原生扩展](../cpp/README.zh-CN.md)

使用线性面亮度图。均匀网格上的单像素通量给出相同形状，像素面积不等时请先将通量除以面积。
请避免使用星等图或对数拉伸后的图像。中心初值应靠近星系中心，起始环处亮度应明显向外下降。
执行拟合需要 C++ 扩展。读取已有结果无需该扩展、Photutils 或 Astropy。

## 选择拟合方式

目标在图像中央时，先用 `fit = image.fit_isophotes()`。初始椭圆以图像中心为原点，
椭率为 0.2，位置角为零。用
`fit.get_closest(25, valid_only=True).plot(ax, color="cyan")`
绘制最接近给定半长轴的可用环。没有可用环时抛出 ValueError。目标偏离中心、梯度弱或
外圈图像不完整时，请检查 `fit.stop_code`。

| 选项 | 行为 |
| --- | --- |
| `method="auto"` | 先按最大的自由谐波项更新。迭代预算过半且达到最低迭代次数后，对仍未收敛的环同时更新各自由参数，并对更新量施加阻尼。 |
| `method="classic"` | 保持单项迭代和近圆修正，便于与先前的求解器对照。 |
| `method="simultaneous"` | 根据同一次拟合的谐波和梯度，同时更新各自由参数。 |
| `sampling="polar"` | 默认沿极角采样，每步约一个像素。 |
| `sampling="eccentric"` | 按偏近点角 E 均匀采样，旋转前坐标为 (a cos E, b sin E)，适用于扁长目标。谐波基底随之变化，包括返回的三、四阶项。 |

例如，`image.fit_isophotes(method="simultaneous", sampling="eccentric")`
同时使用两种可选设置。单环、切片及保存的剖面都会记录所选的 `method` 和 `sampling`。
比较谐波系数时请统一基底。三种方法遵守相同的收敛条件和迭代上限。

## 选择线程数

```python
fit = image.fit_isophotes()           # 自动选择
serial = image.fit_isophotes(threads=1)
limited = image.fit_isophotes(threads=4)
```

处理单张图像时建议使用默认的 `threads=0`。短剖面串行计算。自由拟合常规剖面时
最多使用 2 个线程，密集剖面最多使用 4 个线程。固定几何后上限加倍。
正整数指定本次调用的线程数上限。
若已在并行处理多张图像，建议先给每张图设一个线程。
`OMP_NUM_THREADS` 等 OpenMP 运行时限制、环数和大半径所需的内存都可能进一步
限制线程数。未启用 OpenMP 的构建以串行方式执行相同的拟合。

自由拟合从起始环向内、向外分别传递最近一次收敛的几何参数。
两个线程可以分担两个方向，或同时采样试探椭圆和用于计算梯度的相邻椭圆。
各环的孔径、误差与高阶谐波相互独立，可以使用更多线程。固定几何后所有半径
均可独立测量。仅在测量本身要求各环形状和中心相同时选用固定几何。
不同的线程数上限保留相同的采样、收敛条件和像素求和顺序。

`ImagePlan.fit_isophotes` 与 `FitIsophotes` 接受相同的参数。版本 5 将线程上限移出科学配方，
重建配方时按自动模式执行。需要指定上限时请显式绑定。
`result.provenance.execution_limits` 保留原始计算请求的上限，缓存命中不会改写它。
上限无法说明实际使用了多少线程。在已编译原生扩展的
仓库根目录运行 `uv run --no-sync python benchmarks/compare/isophote_scaling.py`
可比较本机耗时。[基准脚本](../benchmarks/compare/isophote_scaling.py) 会对照串行结果
检查全部列和采样位置。

## 恢复旋转指数盘的几何参数

```python
import numpy as np
from pynbodyext.imaging.image import ImageData, Isophote, IsophoteList

y, x = np.indices((151, 181)) + 0.5
x, y = x - 90.2, y - 74.8
c, s = np.cos(0.55), np.sin(0.55)
r = np.hypot(c*x + s*y, (c*y - s*x) / 0.65)
image = ImageData(100 * np.exp(-r / 25))
fit = image.fit_isophotes(sma0=25, minsma=10, maxsma=60, pa=0.4)
assert isinstance(fit, IsophoteList) and isinstance(fit[0], Isophote)
good = fit[fit.valid]
np.testing.assert_allclose(good.eps, 0.35, atol=0.002)
np.testing.assert_allclose(good.pa, 0.55, atol=0.002)
radius, light, error = good.sma, good.intensity, good.intensity_err
ring = good.get_closest(25)
assert ring.sma == 25
print(ring.ellipticity, ring.ellip_err, ring.b_4, ring.b_4_err)
```

用 `image.fit_isophotes(25)` 得到单行结果。要在不同图像上测量完全相同的半径，
可传入严格递增的正数向量 `sma`，默认从下标 `len(sma) // 2` 开始拟合。
省略 `sma` 时，从 `sma0` 向外乘、向内除以 `1 + step`。
设 `linear=True` 则每次增减 `step`。只保留落在闭区间 `[minsma, maxsma]` 内的环。
默认下限为两个像素宽度，上限为图像较短边的一半。默认起点为十个像素宽度，超出范围时取最近的边界。
代表性像素宽度取两轴各自像素宽度中位数中的较小值。

## 查看并绘制单条等光度线

`IsophoteList` 按半长轴递增顺序保存剖面。用整数下标访问或迭代时，每一项都是一个
`Isophote`。同名属性在剖面上给出整列数组，在单环上给出标量。切片（如 `fit[1:4]`）
和布尔筛选返回新的剖面。每个请求的半径都保留一行，包括拟合失败的环。
直接调用 `get_closest` 时会在全部环中查找。若只需最接近目标半径的有效环，
请先检查 `fit.valid.any()`，再用 `fit[fit.valid].get_closest(25)`。

要在示例图像上叠加拟合结果，请为每次 `plot` 调用显式传入 Matplotlib 的坐标轴对象。
剖面绘制其中的有效环，单环绘图返回一个 `Line2D` 对象。

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
image.display.draw(ax=ax, cmap="gray")
fit[::4].plot(ax, color="cyan", linewidth=0.8)
line = ring.plot(ax, color="orange", linewidth=1.5)
xs, ys = ring.sampled_coordinates()
assert len(xs) == ring.n_data
ax.scatter(xs, ys, s=3, color="orange")
plt.show()
```

`ring.coordinates(n=361)` 给出理想闭合椭圆的坐标。
`ring.sampled_coordinates()` 给出实际保留的采样点，缺测或剔除离群值可能留下缺口。
两个方法返回的 x 和 y 坐标统一使用 x 轴单位。`plot` 会将 y 换算回图像原有的 y 轴单位。
两轴单位不同时，自行绘制采样点也需要换算 y。

### 坐标和掩码

- 所有距离参数均用 x 轴单位的纯数值，包括 `x0` 和 `y0`。两轴单位必须兼容。
  求解器按实际像素中心插值，也支持非均匀网格。物理量输出保留单位，并使用图像的宇宙学换算参数。
- 普通数组按 `[y, x]` 排列，第一个像素中心为 (0.5, 0.5)。从 Photutils 转换时，
  中心两个坐标分别加 0.5。也可在创建 ImageData 时设置
  `extent=(-0.5, nx-0.5, -0.5, ny-0.5)` 来沿用从零开始的中心坐标。
- 椭率 `eps = 1 - b/a` 取值为 [0, 0.95]。`pa` 从 +x 向 +y 计，以弧度表示，周期为 π。
  接近圆形时方位角不稳定。可单独设置 `fix_center`、`fix_pa` 或 `fix_eps`。
  三者均为真时按指定的几何参数采样，适用于测量另一波段。
- 掩码中为 `True` 的像素参与测量。排除 NumPy 掩蔽像素、非有限值和四个插值邻点不全有效的样本。
  可用 `nclip=2, sclip=3` 围绕样本均值做两轮对称剔除。请核对剔除是否影响真实结构。

## 读取结果

每个半径都保留一行。分析前先用 `valid` 筛选。每个方向上只有收敛的拟合才会更新下一环的几何初值。

| stop_code | 含义 |
| --- | --- |
| 0 | 拟合收敛 |
| 1 | 有效采样比例低于 `fflag`，默认为 0.7 |
| 2 | 达到迭代上限，返回尝试中最佳的几何参数 |
| 3 | 样本过少或谐波拟合约束不足 |
| 4 | 固定几何采样，未迭代 |
| 5 | 梯度或几何更新不可靠 |

状态 0 和 4 有效。无法测量的值为 NaN。可用 `fit.to_dict()` 导出各列，
也可继续用 `fit["eps"]` 等字符串下标取列。以下属性对剖面和单环都适用。

| 属性 | 含义 |
| --- | --- |
| `sma`、`x0`、`y0`、`eps`、`pa` | 半长轴、中心、椭率和方位角。`ellipticity` 是 `eps` 的别名。 |
| `n_data`、`n_flag`、`n_iter` | 保留样本数、排除样本数、迭代次数。也可用 `ndata`、`nflag`、`niter`。 |
| `intens`、`rms`、`int_err` | 样本均值、样本标准差和考虑共享像素后的均值标准误差。均值与误差也可用 `intensity`、`intensity_err` 读取。 |
| `int_err_fit` | 固定半长轴，计入重新拟合自由几何参数的一阶影响后的均值误差。也可用 `intensity_err_fit` 读取。 |
| `grad`、`gradient_err`、`gradient_rel_err` | 每个 x 轴单位的径向亮度梯度、两个环亮度均值之差的传播误差除以半径差、相对误差 `grad_error / abs(grad)`。两种误差也可用 `grad_error` 和 `grad_r_error` 读取。 |
| `sarea`、`pix_stddev` | 沿用 Photutils 双线性采样的近似值，名义扇区面积为 2 平方像素，像素标准差为 `sqrt(2) * rms`。 |
| `a3`、`b3`、`a4`、`b4` | 无量纲形状偏离量。也支持 `a_3`、`b_3`、`a_4`、`b_4` 写法及其带 `_err` 后缀的误差。 |
| `tflux_e`、`npix_e`、`tflux_c`、`npix_c` | 椭圆及半径为 `sma` 的同心圆内的像素值之和与像素数。只计入被选中、数值有限且中心落在孔径内或边界上的像素。 |

孔径求和直接累加像素值，保留图像数值的单位。沿环剔除离群样本不会排除孔径内的像素。
对于均匀像素，面亮度之和乘以单个像素面积可得通量。对于非均匀网格，
求通量时需另行将各入选像素的面亮度乘以对应面积再累加。

## 拟合方法和不确定性

默认算法采用 [Photutils 的极角形式](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#geometry-corrections)
实现 Jedrzejewski 方法。沿椭圆以约一个像素的间距进行双线性采样，用普通最小二乘法
拟合一阶和二阶谐波。通常每次用振幅绝对值最大的自由项修正一个几何参数。
收敛容差为 `conver * sqrt(2) * rms_residual`。起始环的最小迭代次数为两倍
`minit`，最高取 `maxit`。

### 近圆等光度线

等光度线接近圆形时，形状的微小变化就可能引起方位角大幅变化。
当椭率和方位角均可自由变化时，求解器在近圆情形下同时使用二阶谐波的两个系数，
更新 `eps * cos(2 * pa)` 和 `eps * sin(2 * pa)` 这两个形状分量，
从而避免除以接近零的椭率。当图像难以分辨椭圆的扁平程度时，
采样的起始方向固定在探测器坐标系中，长轴转动时也保持不变。收敛容差维持原值。

具体而言，若连续三步满足 `eps < 0.01`，或满足 `eps < 0.05` 且长短半轴之差不超过半个
代表性像素，求解器切换采样方式。`eps < 1e-8` 时立即切换。采样方向等角间隔排列，
总数为四的倍数，保持探测器的四重旋转对称性。`eps >= 0.05` 时恢复常规角度步进。
每个新半径都会重新判断。固定方位角时始终使用指定方向。

比较多个近圆环时，建议同时查看这两个形状分量。仅凭 `pa` 跳变很难判断形状是否发生了显著变化。
正圆没有唯一的方位角。用 `eps=0` 和 `fix_eps=True` 固定为圆形时，
传入的 `pa` 仍决定谐波的参考方向。

### 共享像素与误差

求解器使用半长轴大 10% 的外环估计梯度。若梯度缺失或非负，或其绝对值降至上一轮的
三分之一及以下且相对误差不小于 20%，改用半长轴大 20% 的外环重测。
迭代时先根据两组样本的离散程度判断负梯度是否可靠，此时尚未校正共享像素的影响。
最终报告的 `gradient_rel_err` 包含这项校正，因此可能和判断 `stop_code` 时使用的值不同。

误差模型假设插值前各探测器像素的噪声相互独立、方差相同。相邻的双线性采样点可能共用像素。
计算均值和谐波系数的误差时，求解器会传播每个保留采样点的插值权重。
梯度误差还考虑了两个环之间共用的像素。模型未包含预先平滑图像引入的相关性，
也未对星系真实结构造成的亮度起伏建模。

- `x0_err`、`y0_err`、`ellip_err` 和 `pa_err` 由一、二阶谐波系数的标准误差
  通过几何修正公式投影得到。中心误差用 x 轴单位，椭率误差无量纲，方位角误差用弧度。
  固定参数的误差和圆形等光度线的方位角误差为 NaN。
- 去除一阶和二阶后，在残差上依次拟合三阶和四阶谐波。`a3, b3, a4, b4` 分别为
  正弦和余弦系数除以 `sma * abs(grad)`，`b4` 为正表示盘状偏离，为负表示盒状偏离。
- `a3_err`、`b3_err`、`a4_err` 和 `b4_err` 将归一化系数误差与梯度误差的贡献
  按平方和开方合并。估计残差方差时会考虑共享像素和已经拟合的各阶谐波。
  残差不足以约束方差或拟合失败时，相应的形式误差为 NaN。

### 如何选择亮度误差

在指定椭圆上测量时使用 `int_err`。要估计在相同半长轴上重新拟合星系时的测量散布，
可用 `int_err_fit`。它对自由参数的一、二阶谐波约束做线性化，将调整后的均值权重
投影回原像素，计入均值与几何变化的协方差。固定全部几何参数时两种误差相同。
拟合失败、响应矩阵奇异、自由拟合的正圆及未保存此量的旧剖面均返回 NaN。
两者都没有模拟先前平滑、粒子聚集或在多个局部解之间跳转的影响。

### 与 Photutils 的差异

这里参考 [Photutils 3.2.0 源码](https://github.com/astropy/photutils/tree/3.2.0/photutils/isophote)
处理[共享像素引起的相关误差](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#error-estimation)，
计算样本标准差时用 `n_data - 1` 作分母，并逐阶拟合高阶谐波。
[Photutils 3.0.0](https://github.com/astropy/photutils/blob/3.0.0/photutils/isophote/isophote.py)
采用总体标准差，直接对采样亮度分别拟合三阶和四阶谐波。

Photutils 3.2 的 `orientation` 和 `orientation_err` 是带角度单位的 Astropy
`Quantity`。可分别调用 `.to_value("rad")`，再与这里用弧度表示的纯数值
`pa` 和 `pa_err` 比较。比较方位角时应考虑 π 周期。
Photutils 会给自由拟合的圆形初值赋予一个较小的非零椭率，并用连续多个环的梯度误差控制向外扩展。
这里的 C++ 求解器在近圆时采用双分量修正，限制单次形状更新幅度，逐环检查指定的各个半径，
保留拟合失败的行。两种实现都会在反向更新时减小步长。

当前支持正半径上的双线性采样，未提供零半径中心点、列表原地增删或模型图像重建。
[性能基准](../benchmarks/compare/fit_isophotes.py) 在相同半径上比较两个公开接口的完整耗时，
并报告双方均收敛的环上的数值差异。只有运行对照时才需要安装 Photutils。

## 绑定到图像计划

```python
from pynbodyext.calculate import Bin1D, CalculatorBase

xy = Bin1D("x", -10, 10, 200) @ Bin1D("y", -10, 10, 200)
plan = xy["mass.sum"].image.fit_isophotes([1.0, 2.0, 3.0], sma0=2.0)
restored = CalculatorBase.from_key(plan.signature_key)
assert restored.operation == "image.fit_isophotes"
```

对含位置和质量的快照执行 `restored(sim)`。第 4 版 `image.fit_isophotes` Post 返回
`IsophoteList`。读取已保存的剖面时，保留原有数值及误差。要使用修订后的求解器，
请新建计划并重新测量图像。已有图像也可用 `image.post.fit_isophotes(sma=25)`
或 `FitIsophotes(25).apply(image)` 调用相同实现。`.post` 只接受关键字参数。
大掩码会超过签名默认的 128 字节内联限额。
要独立重建此类计划，可从 `pynbodyext.calculate` 导入并调用
`calculator_from_signature(plan.to_signature(inline_array_bytes=plan.settings["mask"].nbytes))`。
已存储的剖面可脱离原图读取。
