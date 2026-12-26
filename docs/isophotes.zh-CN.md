# 拟合椭圆等光度线

[English](isophotes.md) · [ImageData](../pynbodyext/imaging/README.zh-CN.md) · [编译原生扩展](../cpp/README.zh-CN.md)

使用线性面亮度图。均匀网格上的单像素通量给出相同形状，像素面积不等时请先将通量除以面积。
请避免使用星等图或对数拉伸后的图像。中心初值应靠近星系中心，起始环处亮度应明显向外下降。
执行拟合需要 C++ 扩展。

## 恢复旋转指数盘的几何参数

```python
import numpy as np
from pynbodyext.imaging.image import ImageData

y, x = np.indices((151, 181)) + 0.5
x, y = x - 90.2, y - 74.8
c, s = np.cos(0.55), np.sin(0.55)
r = np.hypot(c*x + s*y, (c*y - s*x) / 0.65)
image = ImageData(100 * np.exp(-r / 25))
profile = image.fit_isophotes(sma0=25, minsma=10, maxsma=60, pa=0.4)
ok = profile["valid"]
assert ok.all()
np.testing.assert_allclose(profile["eps"][ok], 0.35, atol=0.002)
np.testing.assert_allclose(profile["pa"][ok], 0.55, atol=0.002)
radius, light = profile["sma"][ok], profile["intens"][ok]
```

用 `image.fit_isophotes(25)` 得到单行结果。要在不同图像上测量完全相同的半径，
可传入严格递增的正数向量 `sma`，默认从下标 `len(sma) // 2` 开始拟合。
省略 `sma` 时，从 `sma0` 向外乘、向内除以 `1 + step`。
设 `linear=True` 则每次增减 `step`。只保留落在闭区间 `[minsma, maxsma]` 内的环。
默认下限为两个像素宽度，上限为图像较短边的一半。默认起点为十个像素宽度，超出范围时取最近的边界。
代表性像素宽度取两轴各自像素宽度中位数中的较小值。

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

状态 0 和 4 有效。无法测量的值为 NaN。`ndata`、`nflag`、`niter` 分别为保留样本数、
排除样本数、迭代次数。`intens` 是保留样本的平均亮度，`rms` 是样本标准差，
`int_err = rms / sqrt(ndata)`。`grad` 为每个 x 轴单位的径向亮度梯度，
`grad_error` 由两个均值的标准误差传播得到。这些误差假设采样点相互独立。
双线性插值会共用像素，因而可能低估不确定性。

算法采用 [Photutils 的极角形式](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#geometry-corrections)
实现 Jedrzejewski 方法。沿椭圆以约一个像素的间距进行双线性采样，拟合一阶和二阶谐波。
每次用振幅绝对值最大的自由项修正一个几何参数。用向外 10% 的环估计梯度，必要时改用 20%。
收敛时要求梯度为负且相对误差不超过 0.5。收敛容差为 `conver * sqrt(2) * rms_residual`。
起始环的最小迭代次数为两倍 `minit`，最高取 `maxit`。去除一阶和二阶后依次拟合三阶和四阶。
`a3, b3, a4, b4` 分别为正弦和余弦系数除以 `sma * abs(grad)`，正的 `b4` 表示盘状偏离。

这里限制单次形状修正幅度，反向更新时减小步长，保留拟合失败的半径，并独立判断梯度是否有效。
当前提供双线性采样的径向剖面，未计算孔径内总通量、几何参数协方差或零半径中心点。
[性能基准](../benchmarks/compare/fit_isophotes.py) 在相同半径上对比两个公开接口的完整耗时。
Photutils 还会计算额外的诊断量，只有运行对照时才需要安装它。

## 绑定到图像计划

```python
from pynbodyext.calculate import Bin1D, CalculatorBase

xy = Bin1D("x", -10, 10, 200) @ Bin1D("y", -10, 10, 200)
plan = xy["mass.sum"].image.fit_isophotes([1.0, 2.0, 3.0], sma0=2.0)
restored = CalculatorBase.from_key(plan.signature_key)
assert restored.operation == "image.fit_isophotes"
```

对含位置和质量的快照执行 `restored(sim)`。已有图像也可用 `image.post.fit_isophotes(sma=25)`
或 `FitIsophotes(25).apply(image)` 调用相同实现。`.post` 只接受关键字参数。
大掩码会超过签名默认的 128 字节内联限额。
要独立重建此类计划，可从 `pynbodyext.calculate` 导入并调用
`calculator_from_signature(plan.to_signature(inline_array_bytes=plan.settings["mask"].nbytes))`。
已存储的剖面可脱离原图读取。
