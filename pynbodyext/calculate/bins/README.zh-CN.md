# 分箱、曲线与图像

[English](README.md) · [计算器](../README.zh-CN.md) · [属性迁移与科学约定](MIGRATION.md) · [测量与后处理决策](../../../docs/adr/0033-bin-measurements-and-posts.md) · [图像操作](../../imaging/README.zh-CN.md) · [维护指引](AGENTS.md) · [按框架添加科学扩展](../../extensions/README.zh-CN.md)

可以先运行[三颗恒星的示例](../../../README.zh-CN.md#30-秒快速开始)，无需快照文件。

每个 `Bin1D` 轴在构造时须选定一种分箱方式。可以指定正整数箱数，如
`Bin1D("r", nbins=25)`，也可以传入 `edges`，或成对传入 `lows` 和 `highs`。
仅按箱数生成边界时能设置 `vmin` 和 `vmax`，缺省端点在运行时从有限值推断。
由计算器或函数给出的箱数也在运行时校验。如果只想查列名，原来的
`Bin1D("r").queries` 请改成 `Bin1D("r", nbins=1).queries`，再调用 `names()` 或 `describe()`。

按箱数生成边界时，带标定的上下界先用各自快照的参数换算。
例如，来自 a = 0.5 快照的 `1 kpc a` 上界，在物理坐标轴上对应 0.5 kpc。
计算器提供的坐标会先换到当前参考系，再生成边界并分配粒子。
显式给出的 `edges`、`lows` 和 `highs` 必须已符合字段单位和标定。
若换算到共动坐标需要 `a` 或 `h`，当前快照必须提供相应的标定因子，不能从上下界借用。
来自不同历元的边界请先换算。受影响的结果需用第 2 版 `Bin1D` 重算，原有固定引用仍可读取原值。

缺测坐标不参与范围推断、分位数计算和分箱。`equaln` 和 `quantile` 采用最终分箱的右端点约定。
按粒子或箱做布尔选择时，若有未知项会报错。选择前请显式处理未知项。
详见 [ADR-096](../../../docs/adr/0096-measurement-boundaries.md)。

轴预览只列首个下界与末个上界。可通过 `axis.mins` 和 `axis.maxs` 检查区间之间的空隙。
已保存网格只预览部分列名，用 `saved.keys()` 查看完整列表。

| 任务 | 入口 |
| --- | --- |
| 执行前检查某个量的定义 | `axis.queries.describe("mass.mean")` |
| 对同一批粒子读取单列或批量计算 | `bins["mass.sum"]` 或 `bins.query("mass.sum", "mass.mean")` |
| 传入字段原名或权重数组 | `bins.stat("mass", "mean", weight=weights)` |
| 按箱编号或逐箱布尔掩码读取粒子 | `bins.particles_at_bin[-1]` 或 `bins.particles_at_bin[mask]`。同一个选择器内不要混用整数和布尔值。 |
| 释放快照后继续使用指定列 | `bins.select("count", "mass.sum")` |
| 在每个非空箱上试算临时函数 | `bins.queries.apply(lambda sub: sub["mass"].max())` |
| 注册可复用的统计量、派生列或值操作 | [扩展示例](#增加一个量或后处理) |

用 [Field3D.volume](../../../docs/volume_rendering.zh-CN.md) 保存一个或多个对齐的笛卡尔场，
释放快照后仍可做投影和体渲染。
在 Bin3D 配方上，`cube["mass.sum.density"].volume.smooth("300 pc").slice("z", 0)`
返回 ImagePlan。可以用 `VolumePost` 注册对整个体网格的测量。

用 `bins[key]` 选列。对结果选列会立即取值，对计算器选列会构造配方。下面假定 `sim`
已居中、扣除系统速度并把盘面对齐到 xy 平面，含位置、质量、速度和所需的粒子族。

## 一次取多列

以下示例假设快照已经居中、对齐盘面，恒星有位置、速度和质量。最后一列用逐箱计算器核对原生求和，常规分析可省略。

```python
import numpy as np

from pynbodyext.calculate import Bin1D, per_bin
from pynbodyext.properties import ParamSum

rings = Bin1D("rxy", 0, "10 kpc", 40)
spin = rings.queries.spin(reference=(0, 0, 1))
total = ParamSum("mass")
job = rings.select(
    "count",
    mass="mass.sum",
    retro=spin.retrograde_fraction,
    check=per_bin(total, unit="Msol", empty=0),
)
table = job(sim.star)
assert table["retro"] is table[spin.retrograde_fraction]

occupied = table["count"] > 0
np.testing.assert_allclose(table["mass"].in_units("Msol")[occupied], table["check"][occupied])
```

`rings[total]` 构建单列配方。选列时，同一计算器配方在每个非空箱执行一次，返回值应为数值标量。大网格优先使用原生统计。空箱默认是 NaN。本例中 `mass.sum` 的空箱保留 NaN，`check` 的空箱填 0。指定的填充值只作用于空箱，按输出单位解释。非空箱内未定义的值保持原样。整个样本为空且需要物理单位时，请显式指定单位。已测值缺少物理单位时不能直接换算。每箱返回固定形状数组可用 `grid.queries.apply`。

`select` 返回脱离粒子的只读表。列名不能重复或遮盖已注册的科学列。归档后仍能用别名和原始查询读取。若多个分支要操作实时网格，把同一个 `rings.with_active([spin.angle_deg, spin.retrograde_fraction])` 计划传给各分支。分别建计划可能重复分配粒子。

先组合轴再统一筛选或变换，例如 `(x @ y).filter(stars)`。逐箱变换必须可逆。临时坐标系还原后可读已测列，要测量新粒子量请重新建网格。原地修改粒子数据后也要重新建网格。

## 在实时网格上指定测量方式

修改参数时请新建计算器或筛选器。实时网格会在复用缓存列或粒子选区前检查配方。

用 `bins.queries.apply(fn, empty=-1)` 为每个非空箱返回标量或固定形状的数组。
物理量应返回 `SimArray`。兼容的单位会结合快照上下文换算到首个报告的单位。
如果快照的宇宙学参数冲突、换算溢出、混合物理量与裸数，或单位彼此不兼容，计算会报错。掩膜分量始终以 NaN 表示，
不受 `empty` 设置影响。所有箱都为空时无法推断单位。使用 `vectorized=True`
时请为每个箱提供结果，包括空箱。

对球壳分箱执行 `bins.star.axes.set_measure_type("r", "linear")` 后，恒星质量
改为除以径向宽度，原先除以球壳体积。父选区和兄弟选区保留原定义。后代选区
按轴继承最近的显式设置，传入 `None` 可恢复继承。解读 `bins.star["mass.density"]`
的单位前可先查看 `bins.star["measure"]`。

## 从径向剖面开始

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", 0, "10 kpc", 40)
r = rings(sim)
r.star["A2"].plot()
r["toomre_q_star"].plot()
bar = r.star.profile.bar(pattern_speed=True)
fit = r["v_circ"].profile.fit()

# 先写配方，稍后在一个或多个快照上执行
detect = rings.profile.bar(pattern_speed=True)
peak = detect(sim.star)
if peak.detected:
    print(peak.length, peak.peak_pattern_speed)
```

`r.star` 保持已有边界，`rings(sim.star)` 在恒星上确定边界。等粒子数分箱时两者可能不同。
单列拟合目前对全部有限点作等权直线拟合，跨断带也使用同一条直线。
拟合时按保存的宇宙学换算因子消除 `a`、`h`，参数可在离线状态转换到物理单位。
`fit.status`、`fit.mask`、`fit.slope` 和 `fit.intercept` 分别给出状态、选点和带单位的参数。
找棒需要多列，因此从整张一维网格进入。若已知要离线找棒，用
`rings.with_active(["A2", "angle2", "pattern_speed2"])` 在目标选区上运行，再保存所需列。已归档的结果只能读取已保存的列。

| 当前网格 | 选列示例 | 范围和约定 |
| --- | --- | --- |
| 一维 `rxy` | `A2`、`phase2`、`angle2`、`pattern_speed2` | 当前选区。复系数用 exp(−imφ)，物理方向为 −phase/m。速率需要粒子速度 |
| 一维 `r` 或 `rxy` | `v_circ`、`omega`、`kappa`、`kappa_squared` | 默认用三维球心距严格小于采样半径的质量，包括下界以内的质量。旧 `vcirc` 使用盘面上的引力加速度 |
| 一维 `r` | `beta`、`sigma_r`、`sigma_theta`、`sigma_phi` | 各球壳扣除均值，排除原点 |
| 一维 `rxy` | `toomre_q_star`、`toomre_q_gas`、`toomre_q_rw` | 用当前选区的引力，各自取恒星、气体或两组分。气体需要 `cs` |

比较速度前先确定引力模型。默认球对称模型只需位置和质量。`method="midplane"`
采样盘面内指向中心的径向加速度分量，可指定物理 Plummer 软化长度。历史列
`vcirc` 对加速度的模取方位平均，有 `smooth` 时用所选粒子的平滑长度软化。
两种测力方式都依赖编译的引力求解器。请先对齐盘面、选齐引力源，再指定恒星或气体示踪组分。

`r["toomre_q_star"]` 让整个选区参与引力，`r.star["toomre_q_star"]` 只计恒星引力。
经典恒星 Q 用 3.36，气体 Q 用 π 和声速的质量加权均方根。双组分
[薄盘近似](https://arxiv.org/pdf/1101.4519#page=4)的两项均采用 π，气体采用热支撑。
其中恒星项乘 3.36/π 换算。若只有一个组分，请显式选对应的 Q。
已有的外部引力曲线仍可传给 `ToomreQ`。

```python
print(rings.queries.names())  # 只按已声明的几何条件列出候选量
mode = rings.queries.fourier(m=4, min_particles=20)
a4 = r.star[mode.amplitude]
curves = rings.profile.select("count", mode.amplitude)(sim.star)
mid = rings.queries.rotation_curve(method="midplane", softening="100 pc")
v = r[mid.v_circ]
print(r.queries.names(), r.queries.describe("toomre_q_rw"))
```

## 比较加权分布

使用 `field[.transform...].statistic[@weight]`。权重是完整字段名，包括 `@` 后面的点号。
含点号的字面字段用 `bins.stat("v.abs", "mean")`，保存或回读时使用返回列的 `.name`。
查询 `v.abs.mean` 则是先对 `v` 取绝对值再求均值。

```python
x = Bin1D("x", "-8 kpc", "8 kpc", 128)
y = Bin1D("y", "-8 kpc", "8 kpc", 128)
bins = (x @ y)(sim.gas)
keys = ("vz.mean@mass", "vz.disp@mass", "vz.rms@mass", "vz.p16@mass", "vz.p84@mass")
columns = bins.query(*keys, method="inverted_cdf")
maps = bins.sph_render.query(*keys, method="inverted_cdf")
width = maps["vz.p84@mass"] - maps["vz.p16@mass"]
median = bins.stat("vz", "median", weight="mass", method="inverted_cdf")
recipe = (x @ y).with_active(["vz.icdf50@mass", "vz.p50@mass"])
```

- `mean`、`disp`（也可用 `dispersion` 或 `std`）、`variance`、`rms` 和 `skewness` 使用总体矩。
  方差的单位为原单位的平方，偏度无量纲，常值场的偏度无定义。
  `min` 和 `max` 不接受显式权重。
- 粒子的 `median`、`med` 和 `p0` 至 `p100` 保留历史插值。按值排序后，从累计权重和总权重中去掉首项权重，所得比值作为插值坐标。
  对取值 [1, 3]、权重 [1, 3]，该方法的中位数为 2，累计分布左逆为 3。
  可用 `icdf50`、`icdf84.5` 或 `method="inverted_cdf"` 选择左逆。
  批量返回的字典保留请求键，列名和来源信息记录选定的方法。预先声明的配方和归档回读使用显式 `icdf` 写法。
- 归一化统计跳过非有限样本对及零权重，拒绝有限负权重，无有效样本时返回 NaN。
  有符号加总保留相应单位。显式数组权重用单位一致的一整列传入。
  先处理掩码，例如把排除项权重置零。
- SPH 将输入权重乘以每个网格中心的核贡献。默认所有统计共用支撑范围。
  要对照历史渲染结果，使用 `bins.sph_render(sampling="pynbody")`。
  此模式支持 count、sum、mean、RMS，沿用上游像素分配和单精度范围，使用前请检查单位量级。
- [相机查询](../../viz/README.zh-CN.md#查询沿射线的分布)以光程为基础。
  要复现常值场的 `vz.p50@rho`，应将相同的射线段按像素分组，再用 `vz.icdf50@column` 和 `column = rho * length`。
  将兼容的查询合批可以复用邻居、排序和矩的计算。

## 在多张图中复用 SPH 平滑长度

对同一批气体粒子只准备一次平滑长度，之后可以改变投影方向或分辨率。
每个网格会把长度换算到自己的坐标单位。

```python
from pynbodyext.calculate import Bin1D, prepare_sph

gas = sim.gas
lengths = prepare_sph(gas, cache=".cache/sph")
print(lengths.smooth, lengths.cache_hit)
x, y, z = (Bin1D(axis, "-8 kpc", "8 kpc", 256) for axis in "xyz")
face = (x @ y)(gas).sph_render(prepared=lengths, sampling="pynbody", workers=2)
maps = face.query("vx.mean@mass", "vy.mean@mass", "vz.rms@mass")
edge = (x @ z)(gas).sph_render(prepared=lengths)["mass.sum"]
```

只用一个网格时，直接写 `bins.sph_render(cache=".cache/sph")` 即可按需准备。
同一个渲染视图中，缓存目录和 `prepared=lengths` 二选一。`cache=None` 或 `"memory"`
只用内存，跨网格复用时请保留返回的 `PreparedSPH` 对象。
磁盘只缓存平滑长度，`cache_hit` 表示是否读到了通过校验的磁盘记录。

- 默认的 `smooth="snapshot"` 以 `sim["smooth"]` 为准，包括手工赋的值。
  整个粒子族没有预存平滑长度时，缓存命中可跳过近邻搜索。
  切片仍要核对父级的平滑长度，因为邻居可能在选区外。
  `smooth="kdtree"` 忽略预存值，在当前选区内估算长度。视图继承准备时选定的来源。
- 校验涵盖快照、粒子族、选区及顺序、位置、质量、可用的粒子 ID、单位、换算参数、
  周期盒、求解设置和版本。磁盘记录缺失或损坏时会重新生成并原子写入。
  若传入的准备对象不匹配，网格会在构建渲染计划时抛出 `ValueError`。
  修改快照后，请先更新已失效的 `smooth` 字段，再重新准备长度和创建视图。
- 只有 `sampling="pynbody"` 会并行执行独立投影。同一次 `.query()` 中，均值和 RMS
  只有在权重和有限值样本掩码均一致时才共享分母。每张图保留原粒子顺序。
  `workers=1` 串行执行，默认的 `None` 最多用 4 个工作线程，也可用正整数指定上限。
  传入核函数实例时始终串行。默认的 `sampling="center"` 保持原有网格中心采样，
  不受线程上限影响。

### 复用 pynbody 的长度和树

同一快照、同一粒子族反复作图，优先用默认的 `gas["smooth"]`。如果磁盘上没有这个字段，
pynbody 会在首次访问时派生并保留它。再次访问已有字段可以直接使用，不必再准备或建树。
切片继承母样本的邻域。只有需要按选区重新定义邻域时才用 `smooth="kdtree"`。
它可借用同一选区已建的树，仍会重新搜索邻居，建议跨网格传入同一个 `prepared` 对象。

显式搜索保留原有的平滑长度和来源，并恢复树上已有的平滑长度引用，以便后续 `rho` 计算
选择相容的邻域。磁盘命中不会把长度写回快照。之后首次访问 `rho` 仍可能触发搜索。
请勿在搜索过程中并发修改同一棵树。改变坐标、盒长或邻居数后，先刷新失效的树和派生字段。

### 二维中心采样

`sampling="center"` 在合适的二维网格上自动跳过无法到达当前行块的粒子图像，保留周期副本和累加次序。
将 `"count"`、`"mass.density"` 和 `"temp.sum@mass"` 放在一次 `.query()` 中，可以共享核权重并直接累加。
含均值、弥散度、分位数、扩展统计或极端权重的批次保留原来的配对归约。
原生并行使用 OpenMP，线程数由 `OMP_NUM_THREADS` 控制。没有原生扩展时继续用 NumPy。
见[原生实现](../../../cpp/README.zh-CN.md)与[基准](../../../benchmarks/README.zh-CN.md)。

## 选择一张图

```python
x = Bin1D("x", "-8 kpc", "8 kpc", 128)
y = Bin1D("y", "-8 kpc", "8 kpc", 128)
mass = (x @ y)["mass.sum"]
image = mass(sim.star).image
print(image.gini(), image.m20())
clumps = image.clumps(threshold="1e5 Msol", min_pixels=5)

blurred = mass.image.psf(fwhm=0.5)
gini = blurred.gini()
print(gini(sim.star))
```

这里的 Gini 和 M20 描述恒星质量分布。测光请换成目标波段的通量，
面亮度输入另传 `surface_brightness=True`。图像的行对应 y，列对应 x。
带网格的掩码会自动转换方向，普通数组按图像行列顺序传入。
裸核宽取轴的坐标单位，也可传入 `"500 pc"`、`pynbody.units.Unit("500 pc")` 或标量 `SimArray`。
从分箱创建的图像会保留 `a` 和 `h`，可在归档后换算物理核宽和阈值。
`.smooth(sigma=...)` 和 `.noise(sigma=..., seed=42)` 返回可继续处理的图像。
连通域结果含 `labels`、`count`、`gini` 和 `m20`。完整图像 API 仍在 `image.process` 与 `image.display`。

```python
from pynbodyext.calculate import Gini, ImageClumps, Pipeline, PSF

# ImageClumps 是可独立配置、复用和回放的 ImagePost
segments = ImageClumps("1e5 Msol", min_pixels=5)
groups = segments.apply(image)
find_groups = segments(blurred)
smoothed_groups = find_groups(sim.star)

# 与上面的 gini 配方具有相同签名
job = Gini()(PSF(fwhm=0.5)(mass.image))
now = Gini().apply(image)
shape = Pipeline({"g": blurred.gini(), "m": blurred.m20()})
values = shape(sim.star)
receipt = shape.run(sim.star)
```

`op(source)` 将操作绑定到一个上游计算器，`op.apply(value)` 直接处理已测值。
相同作用域的 Pipeline 分支可复用共同上游。需要多列归档时用 `with_active` 显式声明，
特别是在临时坐标变换恢复前需完成测量的情况。

`Bin2D(x, y)` 等价于 `x @ y`，`Bin3D(x, y, z)` 等价于 `x @ y @ z`。
三者和 `Bin1D` 共享执行器，标量列按维数分别给出 `Field1D`、`Field2D` 与 `Field3D`。
索引、`.query()` 和 `.stat()` 都保留相应的类型，方便编辑器补全。
一维提供 `.profile`，二维选列后提供 `.image`。轴数来自运行时配置时可在结果上用
`as_1d()`、`as_2d()`、`as_3d()` 检查并收窄。物理轴条件始终检查真实字段名。

## 处理二维字段

二维测量计划和已测得的 `Field2D` 共用同一组 `.post` 操作，输入保持分箱轴序 `[x, y]`。
若算法要求像素按 `[y, x]` 排列，请用 `.image.post`。
下面的例子分别在执行前绑定操作、在测量后直接调用，统计含有粒子的网格数。

```python
from dataclasses import dataclass
import numpy as np
import pynbody
from pynbodyext.calculate.bins.arrays import Field2D
from pynbodyext.calculate.nodes.post import Post

@dataclass(frozen=True)
class OccupiedCells(Post[Field2D, int], name="occupied_cells"):
    family = "field"

    def process(self, field: Field2D) -> int:
        return int(np.count_nonzero(np.asarray(field) > 0))

from pynbodyext.calculate import Bin1D

sample = pynbody.new(star=3)
sample["pos"][:, 0] = [-0.5, -0.5, 0.5]
x = Bin1D("x", edges=[-1, 0, 1])
y = Bin1D("y", edges=[-1, 1])
counts = (x @ y)["count"]
job = counts.post.occupied_cells()
assert job(sample) == counts(sample).post.occupied_cells() == 2
```

要把这个操作放入包内，将类和它所需的导入写在 [field_posts](../../extensions/field_posts/)
下的公开模块中。样本与调用代码单独保留。在新进程中，
`Post.for_family("field")` 或 `dir(counts.post)` 会自动发现该操作。

## 增加一个量或后处理

```python
from dataclasses import dataclass
import numpy as np
from pynbodyext.calculate import derived, statistic, ImagePost, ProfilePost, ProfileData
from pynbodyext.imaging.image import ImageData

@statistic(version=1)
def spread(values):
    return np.ptp(values)

@derived(version=1, ndim=1, axis="rxy", requires=("count",))
def populated(grid, *, minimum: int = 10):
    return grid["count"] >= minimum

@dataclass(frozen=True)
class FinitePixels(ImagePost[int], name="finite_pixels", version=1):
    def process(self, image: ImageData) -> int:
        return int(np.isfinite(image.data).sum())

@dataclass(frozen=True)
class StrongRings(ProfilePost[int], name="strong_rings", version=1,
                  axis="rxy", requires=("A2", "count")):
    threshold: float = 0.2

    def process(self, profile: ProfileData) -> int:
        a2 = profile.columns["A2"]
        return int(np.count_nonzero((a2 > self.threshold) & (profile.columns["count"] >= 20)))

spread_mass = r["mass.spread"]
mask = r[populated(minimum=20)]
n = FinitePixels()(mass.image)(sim.star)
n_now = image.post.finite_pixels()
count_job = rings.profile.apply(StrongRings(threshold=0.3))
count_now = r.star.profile.post.strong_rings(threshold=0.3)
```

- 单箱归约用 `@statistic`。同网格上逐箱对应的字段用 `@derived`，
  默认值可直接写 `r["populated"]`，参数化请求使用查询对象。
- 用 `requires` 声明共用的输入。例如，两个需要 `"mass.sum"` 的字段可以在同一网格上
  复用该列。定义 `request = populated(minimum=20)` 后，可用 `r[request]` 和 `r.star[request]`
  分别查询全部粒子和恒星。每个子集独立计数。替换上游插件后，依赖它的缓存列会失效，
  包括已持有的 SPH 视图中的列。
- 加权统计函数用第二个参数接收权重。`spread` 这样只有一个参数的统计函数会拒绝
  `"mass.spread@mass"`。要支持 SPH，还需通过 `sph=` 提供计入核权重的归约函数。
- 为派生字段选用独立的标识符，例如 `mean_stellar_mass`。`Bin1D.derived` 和
  `BinNDResult.derived` 都拒绝含点号的名称。即使设置 `overwrite=True`，也不能占用
  `mass.mean`、`density` 或 `mass.density` 等保留查询名。粒子字段的原名若包含点号，
  请用 `bins.stat("v.abs", "mean")` 指定字段与统计量。
- 自定义 `BinStatisticBase.valid(cls, key)` 可能在类创建时就被调用，用于检查保留名称。
  请在方法中用 `cls` 引用当前类。
- 只消费已测值的操作继承 `Post[输入类型, 输出类型]`。曲线用 `ProfilePost`，
  单曲线读取 `profile.y`，联合分析按 `requires` 取列。图像分析用 `ImagePost`，
  返回新图且要继续串接时用 `ImageTransform`。
- 包内扩展分别放入对应的[宿主目录](../../extensions/README.zh-CN.md)。
  首次调用 `ImagePost.available()`、`ProfilePost.available()` 或 `dir(image.post)`
  时会发现相应操作。对于包外扩展，在执行和回放的进程里都要导入其定义模块。
  静态类型检查优先用显式类名。算法语义变更时提升版本。

## 区分两种棒速

```python
from pynbodyext.properties import DehnenBar

window = DehnenBar(diagnostics=True)(sim.star)
if window.detected:
    print(window.pattern_speed, window.pattern_speed_error)
    print(window.angle, window.angle_error, window.angle_speed_correlation)
```

`.profile.bar(pattern_speed=True)` 给出峰值环速率。`DehnenBar` 在重叠窗识别棒后
需要重新对粒子加窗并计算通量项，独立执行。默认 `analysis="fft"`，可选 `"direct"`。
`region=(inner, outer)` 以 kpc 指定窗口并跳过自动识别，`selection="fixed"` 只表示按指定窗测量。
[误差估计](https://arxiv.org/pdf/2211.00674#page=7)以窗口固定为条件，未计入定心、盘面和选窗的系统误差。
