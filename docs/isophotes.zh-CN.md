# 拟合椭圆等光度线

[English](isophotes.md) · [ImageData](../pynbodyext/imaging/README.zh-CN.md) · [编译原生扩展](../cpp/README.zh-CN.md)

使用线性面亮度图。均匀网格上的单像素通量给出相同形状，像素面积不等时请先将通量除以面积。
请避免使用星等图或对数拉伸后的图像。中心初值应靠近星系中心，起始环处亮度应明显向外下降。
执行拟合需要 C++ 扩展。读取已有结果无需该扩展、Photutils 或 Astropy。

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
| `intens`、`rms`、`int_err` | 样本均值、样本标准差和均值标准误差 `rms / sqrt(n_data)`。均值与误差也可用 `intensity`、`intensity_err` 读取。 |
| `grad`、`gradient_err`、`gradient_rel_err` | 每个 x 轴单位的径向亮度梯度、两个环亮度均值之差的传播误差除以半径差、相对误差 `grad_error / abs(grad)`。两种误差也可用 `grad_error` 和 `grad_r_error` 读取。 |
| `sarea`、`pix_stddev` | 沿用 Photutils 双线性采样的近似值，名义扇区面积为 2 平方像素，像素标准差为 `sqrt(2) * rms`。 |
| `a3`、`b3`、`a4`、`b4` | 无量纲形状偏离量。也支持 `a_3`、`b_3`、`a_4`、`b_4` 写法及其带 `_err` 后缀的误差。 |
| `tflux_e`、`npix_e`、`tflux_c`、`npix_c` | 椭圆及半径为 `sma` 的同心圆内的像素值之和与像素数。只计入被选中、数值有限且中心落在孔径内或边界上的像素。 |

孔径求和直接累加像素值，保留图像数值的单位。沿环剔除离群样本不会排除孔径内的像素。
对于均匀像素，面亮度之和乘以单个像素面积可得通量。对于非均匀网格，
求通量时需另行将各入选像素的面亮度乘以对应面积再累加。

## 拟合方法和不确定性

算法采用 [Photutils 的极角形式](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#geometry-corrections)
实现 Jedrzejewski 方法。沿椭圆以约一个像素的间距进行双线性采样，拟合一阶和二阶谐波。
每次用振幅绝对值最大的自由项修正一个几何参数。用向外 10% 的环估计梯度，必要时改用 20%。
收敛时要求梯度为负且相对误差不超过 0.5。收敛容差为 `conver * sqrt(2) * rms_residual`。
起始环的最小迭代次数为两倍 `minit`，最高取 `maxit`。去除一阶和二阶后依次拟合三阶和四阶。
`a3, b3, a4, b4` 分别为正弦和余弦系数除以 `sma * abs(grad)`，
`b4` 为正表示盘状偏离，为负表示盒状偏离。

以下误差估计假设采样点相互独立。相邻双线性采样点可能共用像素，因此形式误差可能低估真实不确定性。

- `x0_err`、`y0_err`、`ellip_err` 和 `pa_err` 由一、二阶谐波系数的标准误差
  通过几何修正公式投影得到。中心误差用 x 轴单位，椭率误差无量纲，方位角误差用弧度。
  固定参数的误差和圆形等光度线的方位角误差为 NaN。
- `a3_err`、`b3_err`、`a4_err` 和 `b4_err` 将归一化系数误差与梯度误差的贡献
  按平方和开方合并。一、二阶联合拟合，随后依次拟合三阶、四阶，
  估计残差方差时的自由度分别为 `n_data - 5`、`n_data - 7` 和 `n_data - 9`。
  自由度不足或拟合失败时，相应误差为 NaN。

### 与 Photutils 的差异

[Photutils 3.0.0 源码](https://github.com/astropy/photutils/blob/3.0.0/photutils/isophote/isophote.py)
计算 `rms` 时采用总体标准差，并直接对采样亮度分别拟合三阶和四阶谐波。
这里计算 `rms` 时用 `n_data - 1` 作分母，并在上一步的残差上逐阶拟合高阶谐波，
与[新版 Photutils 算法](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#deviations-from-ellipses)一致。
Photutils 3.2 的[误差估计](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#error-estimation)还考虑了共用像素引起的相关性。

这里限制单次形状修正幅度，反向更新时减小步长，保留拟合失败的半径，并独立判断梯度是否有效。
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

对含位置和质量的快照执行 `restored(sim)`。第 2 版 `image.fit_isophotes` Post 返回
`IsophoteList`。已有图像也可用 `image.post.fit_isophotes(sma=25)`
或 `FitIsophotes(25).apply(image)` 调用相同实现。`.post` 只接受关键字参数。
大掩码会超过签名默认的 128 字节内联限额。
要独立重建此类计划，可从 `pynbodyext.calculate` 导入并调用
`calculator_from_signature(plan.to_signature(inline_array_bytes=plan.settings["mask"].nbytes))`。
已存储的剖面可脱离原图读取。
