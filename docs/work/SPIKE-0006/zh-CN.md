# SPIKE-0006 · BinND 测量与后处理 API

[English](en.md) · [当前版本可运行的示例和验证](handoff.md) · [已有计算器契约](../../../pynbodyext/calculate/REFERENCE.md)

**第三版设计已获批准。** 下文保留评审时的提案。已实现范围见 [FEAT-0044](../FEAT-0044/zh-CN.md) 和[分箱使用指南](../../../pynbodyext/calculate/bins/README.zh-CN.md)。

这一版把日常操作放回分箱对象。只导入 `Bin1D` 就可以做径向剖面、二维形态和批量分析。先约定三件事。

- `bins[key]` 选量。返回的每一列与原网格对齐。
- `.profile` 处理曲线或一组剖面，`.image` 处理选定的二维图。要看一个操作需要哪些输入，就看它放在哪个对象上。
- 传入 `sim` 的位置决定什么时候算。先传得到实测值，最后传就把整个过程变成可复用的 Calculator。

## 结果

这份设计形成了 [ADR-033](../../adr/0033-bin-measurements-and-posts.md) 和 [FEAT-0044](../FEAT-0044/zh-CN.md)。下文保留当时的备选方案。

[PR #84](https://github.com/wx-ys/pynbody-extras/pull/84) 于 2026-12-20 合并（`0fd87a8`）。[验证记录](handoff.md)

## 1 · 首次使用

假设 `sim` 已居中、扣除系统速度并对齐盘面，同时含恒星与气体，气体有声速 `cs`。分箱的四个位置参数仍是字段、下界、上界、箱数。

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", 0, "10 kpc", 40)
r = rings(sim)
r["toomre_q_star"].plot()
r["toomre_q_gas"].plot()
r["toomre_q_rw"].plot()
r.star["A2"].plot()
bar = r.star.profile.bar(min_bins=3)
fit = r["v_circ"].profile.fit(model="linear")
```

`r.star` 沿用原来的环边界。`A2` 是一条已经带轴的曲线。找棒还需要二阶方向与环边界，所以从 `r.star.profile` 开始。拟合只需要所选的圆速度曲线，所以从 `r["v_circ"].profile` 开始。三种 Q 的示踪组分由键指定，引力源为 `r` 当前选区。

### 二维图像也从选列开始

```python
x = Bin1D("x", "-8 kpc", "8 kpc", 128)
y = Bin1D("y", "-8 kpc", "8 kpc", 128)
xy = x @ y

image = xy(sim.star)["mass.sum"].image
print(image.gini(), image.m20())
blurred = image.psf(fwhm=0.5)
clumps = blurred.clumps(threshold="1e5 Msol", min_pixels=5)
blurred.display.draw()
```

这里测的是恒星质量的形态。测光需要对应波段的通量，面亮度另传 `surface_brightness=True`。例中两轴以 kpc 为单位，`0.5` 表示 0.5 kpc。`image` 仍是已有的 `ImageData`，旧的 `image.process.morphology.gini()` 和 `image.process.psf.convolve(...)` 继续可用。

### 换成批处理只需把 sim 放到最后

```python
mass = xy["mass.sum"]
p = mass.image.psf(fwhm=0.5).gini()
g = p(sim.star)

detect = rings.profile.bar(min_bins=3)
bar = detect(sim.star)
q = rings["toomre_q_star"](sim)
```

`p` 是 Calculator，也能放到 Pipeline、调用 `p.run(sim.star)` 查看回执。`rings(sim).star` 先定边再选星，`rings(sim.star)` 先选星再定边。例中的边界固定，等粒子数分箱时要区分这两种操作。

## 2 · 最底层的 Post 契约

建议采用 `p = PostType(**配置)(上游)`。它像装饰器一样包装一个 Calculator，生成新的节点，可连续套用。`p(sim)` 仍执行原有 DAG。上例的同一张图可以这样处理。

```python
from pynbodyext.calculate import Gini, PSF

blur = PSF(fwhm=0.5)
score = Gini()
p = score(blur(mass.image))
g = p(sim.star)

g_now = score.apply(blur.apply(image))
```

| 表达式 | 语义和返回值 |
| --- | --- |
| `op = PSF(fwhm=0.5)` | 不可变、可复用的 `ImagePost[ImageData]` 配置。尚未绑定上游 |
| `op(source)` | 只接受公开值符合输入类型的 Calculator，绑定为单源后处理节点。只构图，不执行 |
| `op.apply(value)` | 对已取得的输入直接求值。与绑定路径共用校验和 `process(value)` |
| `op(source)(sim)` | 返回公开值。`op(source).run(sim)` 才返回完整 Result |
| `mass.image.psf(...).gini()` | 上面同一组节点的快捷写法。两个入口生成相同的规范化签名和依赖 |

**为什么把配置和节点分开。** 现有 [Calculator](../../../pynbodyext/calculate/nodes/mixins.py) 已用 `__call__` 执行模拟输入，[PostprocessorBase](../../../pynbodyext/calculate/nodes/postprocessors.py) 要求构造时传入唯一的动态 `source=`。保留它们。新增 `Post[In, Out]` 描述配置和 `process(value: In) -> Out`。绑定时由通用适配器 `BoundPost(PostprocessorBase[Out])` 保存 `source`、操作 ID、版本和规范化静态参数。`op(value)` 给出 `op.apply(value)` 提示，避免同一个调用同时猜测数据、计算器和可调用对象。

**后处理可以读什么。** 它能读取已声明且已物化的数值、边界、单位、有效掩码和来源描述，输出标量、记录、标签、曲线、新图像或别的可编码产品。可以跨箱拟合、改变输出几何。输入只读，禁止经 `.bins.sim` 回读粒子、触发惰性测量、运行上游、访问存储或绘图。`Result`、`RecordRef` 不能直接充当上游。需要多路动态值时先用具名 Pipeline 合为一个输入，沿用 [ADR-014](../../adr/0014-dag-value-postprocessors.md) 的作用域、失败清理和回执。

```python
from pynbodyext.calculate import Pipeline

both = rings.with_active(["toomre_q_star", "toomre_q_gas"])
obs = mass.image.psf(fwhm=0.5)
shape = Pipeline({"gini": obs.gini(), "m20": obs.m20()})
values = shape(sim.star)
```

两个图像指标共用 `obs`，同一作用域下只卷积一次。显式 `with_active` 用于一次保存多列或共享同一张网格，保持替换语义。两个分别构造的不同选列节点不承诺自动合并。`both(sim)` 在同一网格复用引力曲线。

## 3 · 维数、字段类型与编辑器补全

只维护一套 [BinND 执行器](../../../pynbodyext/calculate/bins/executor.py)、一套网格缓存和一套归档格式。`Bin2D(x, y)` 和 `Bin3D(x, y, z)` 若导出，仅作为 `x @ y` 和 `x @ y @ z` 的有类型构造函数。保留现有 `BinND` 签名与运行时身份。`isinstance` 判断用原类，维数看真实轴数。

| 构造 | 网格公开类型 | 标量选列的公开类型 | 补全范围 |
| --- | --- | --- | --- |
| `Bin1D(...)` | `Bin1DResult` | `Field1D` | 网格的 `.profile.bar` 等多列操作，单列的 `.profile.fit` 等曲线操作 |
| `x @ y` | `Bin2DResult` | `Field2D` | 选列后有 `.image`。网格没有默认图像 |
| `x @ y @ z` | `Bin3DResult` | `Field3D` | 不提供前两者。预留 `.volume`，等实际有体数据操作再公开 |
| `BinND(dynamic_axes)` | 通用 `BinNDResult` | 通用字段 | 轴数未知时仅有通用能力，通过 `as_1d()`、`as_2d()` 等检查并收窄 |

1. **静态层。** 上表是类型视图。用泛型传递标量列的类型，给 `@` 写 1+1、2+1、1+2 的重载。网格、子选区、归档和选列 Calculator 同步携带维数。`grid[key]` 返回字段，`plan[key]` 返回带对应方法的字段 Calculator。`BinQuery[T]` 则明确返回 T。`filter`、`transform`、`with_active`、保留几何的 `in_units` 保持具体类型。分开描述活网格与只读归档，归档没有 `.star` 粒子筛选能力。
2. **严格补全。** 现有 [BinsArray](../../../pynbodyext/calculate/bins/arrays.py) 基类已有 `image`，快照还会动态转发属性。单加 `Literal[1]` 会泄露提示。用窄的 Protocol 或随包发布的类型声明描述查询返回面，公共字段类型保留 NumPy 运算、单位、几何和 `plot`。只有二维字段声明 `image`。保留运行时 `BinsArray.image` 和已有桥接注解。规避 `__getattr__ -> Any` 吞掉负例。须验证与现有明确要求 `BinsArray` 的参数互操作，随 wheel 发布 `py.typed`。
3. **运行时。** 检查 `shape_bins`、实际轴数及顺序、标量列完整性、物理轴和单位。`(nr, nmodes)` 是模式向量，不能当图。切片、转置或降维后失去网格的数组不能继续当原图。`ndim=1` 不保证 `rxy`。`Bin1D("r", alias="rxy")` 仍为球壳。通过条件过滤运行时目录，执行前再验证。静态补全保证维数，物理可用性以实际网格为准。
4. **验收。** [类型样例](handoff.md)只证明接口可表达。实际实现还需在安装后的包上检查 mypy 和编辑器，覆盖旧注解、算术、作用域、动态轴和离线回读。现有任意名称的 Pipeline 结果字典无法为每个分支推断精确类型。

## 4 · 让派生量成为可发现的键

`derived` 表示同一网格上的可复用字段。它可以用已知列，也可以声明需要当前选区的粒子、逐箱成员或全选区引力。是否一一对应原网格、所需输入是否能明确声明，比输出恰好长为 `nbins` 更重要。每个键只代表一列，有共同输入的列可在一个数值内核中成组计算。

| 建议默认键 | 限定条件 | 物理定义 |
| --- | --- | --- |
| `A2`、`phase2`、`angle2` | 一维 `rxy`，当前选区 | 二阶振幅、复系数相位、物理方向。沿用 `exp(−imφ)`，因此 `angle2 = −phase2 / 2` |
| `pattern_speed2` | 同上，另需速度 | 固定环成员二阶速率。只请求振幅或方向时不读速度 |
| `v_circ`、`omega`、`kappa` | 一维 `r` 或 `rxy` | 沿用 RotationCurve 默认球对称引力模型。旧 `vcirc` 保持自己的定义 |
| `beta`、`sigma_r`、`sigma_theta`、`sigma_phi` | 一维 `r` | 扣除每壳各分量均值后的球坐标弥散与速度各向异性。原点排除，径向弥散为零时 β 未定义 |
| `toomre_q_star` | 一维 `rxy`，恒星 | 经典恒星盘 Q，分母含 3.36 |
| `toomre_q_gas` | 一维 `rxy`，气体 | 声速质量加权 RMS，默认 `cs`，分母含 π |
| `toomre_q_rw` | 一维 `rxy`，两种组分 | 建议的双组分薄盘近似，待科学评审。键名保留方法，避免 `toomre_q` 随数据自动换公式 |

**双组分选择。** 建议首个版本采用 [Romeo & Wiegert 2011 式 1、6–7](https://arxiv.org/pdf/1101.4519#page=4)。使用同一半径、同一选区引力的 κ 和各自的面密度。两项均定义为 `qᵢ = κσᵢ/(πGΣᵢ)`，所以 `q★ = (3.36/π) × toomre_q_star`。令 `W = 2σ★σg/(σ★²+σg²)`，则 `1/Q = 1/min(q★,qg) + W/max(q★,qg)`。首版建议用气体声速 RMS 作热支撑近似，在来源中明确记录。若采用湍动、厚盘或其它模型，需明确参数并另作科学验证。缺少必需字段报错，环内任一组分采样不足、零质量或 κ 未定义则为 NaN，不自动退化成另一个键。

**示踪与引力。** `r["toomre_q_star"]` 取当前全选区的引力与恒星的面密度和运动学。`r.star["toomre_q_star"]` 的引力也只来自恒星。旧的独立引力曲线输入保留显式 Calculator 依赖。

**用默认键起步，调参时才看目录。** `r.queries.names()`、`r.stat.keys()` 和交互式方括号补全共用同一目录。`describe` 说明轴、粒子列、单位、默认值、可用性与依赖，不触发计算。默认 Fourier 快捷键按有限模式集 1…6 注册。其它阶数或非默认设置通过具名参数构造不可调用的查询值，避免在字符串中解析参数。

```python
mode = rings.queries.fourier(m=4, min_particles=20)
r.star[mode.amplitude].plot()
a4 = rings[mode.amplitude](sim.star)

mid = rings.queries.rotation_curve(method="midplane", softening="0.1 kpc")
r[mid.v_circ].plot()
r.queries.describe("toomre_q_rw")
```

`mode.amplitude` 是带类型的查询描述，未绑定具体粒子。`r.star[mode.amplitude]` 与配方都在使用处解析选区。相同默认参数和快捷键共享定义与缓存。以真正的 m 编号选列，单列恢复为带轴的连续数组，原多模式结果保留原布局。

## 5 · 一维和二维的 Post 扩展

| 输入入口 | 绑定时准备的公开值 | 适用例子 |
| --- | --- | --- |
| `r["v_circ"].profile` | 单曲线 `ProfileData`，含 x、y、上下界、单位、掩码、断带和来源 | 拟合、极值、斜率、形状分类 |
| `r.star.profile` | 按操作声明准备同网格、同选区的多列 `ProfileData`，按列名读取 | 峰值环找棒、多条曲线联合分类 |
| `xy(sim)["mass.sum"].image` | 单张 `ImageData`，含行列方向、边界、单位与操作记录 | PSF、平滑、Gini、M20、分割、团块 |

**一维。** `.profile.fit(model="linear")` 只作用于单列。建议线性基准先明确有效点、拟合区间、权重和跨断带规则，返回斜率、截距及单位、有效掩码和状态。协方差不可估时标明原因。模型和分类器有版本，不能把匿名回调写进可回放配方。`.profile.bar()` 只给整张一维网格提供。`PeakBar` 声明 `axis="rxy"` 和 `requires=("A2", "angle2")`。开启 `pattern_speed=True` 才加入 `pattern_speed2`。快捷入口展开为 `PeakBar(...)(rings.profile.select(...))`，选列由声明生成。对活结果由同一选列器先准备数据，再交给 `apply`。离线缺角度时报告缺失键，绝不从振幅猜测。每个 ProfilePost 明确消费一条曲线或若干具名列。

**二维。** `mass.image` 在选列配方上是能产出 `ImageData` 的 `ImagePlan`。`psf` 等图像到图像的操作仍可串接。`gini`、`m20`、`clumps` 返回各自类型，后续只能接收该类型的操作。新入口封装已有 [图像处理](../../../pynbodyext/plot/image/REFERENCE.md)。交互方法和绑定方法使用同一组低层纯函数。`plot.image` 仅处理值，[不在运行时导入 calculate](../../../tests/test_image_boundary_contract.py)。`calculate.bins` 里的适配器按需导入图像函数，显示始终留在 `image.display`。

[ImageClumps](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/clumps.py) 已经是 PostprocessorBase。保留旧 `source=`、`field=` 和投影字典适配，在下层共享纯分割函数，`.image.clumps(...)` 直接使用选好的图。结果包含 `labels/count/gini/m20`，背景标签 0，标签 i 对应表的第 i−1 行，保留阈值单位、4/8 邻接和最小像素数。`ParticleClumps` 仍在粒子层。

**几何和掩码。** 分箱标量列和同网格掩码从 `(x,y)` 转到 `(row=y,column=x)` 一次，方形图也一样。普通图像保持行列顺序。平滑、PSF、固定种子噪声、分割和自适应分区逐个加入可回放清单。核宽先换成两轴单位，再按 `(dy,dx)` 换算一次。遇到物理核不支持的非等距网格或断带应拒绝。核、归一化、边界策略、掩码和随机种子都进入配方，不能仅靠 `ImageOp` 历史反推。

Gini 用绝对通量。M20 要求非负通量与可比较的坐标单位，保留跨越 20% 阈值的并列像素。默认排除非有限像素，保留有限零值。[实测例子](handoff.md)排除三个空箱时 Gini 为 0.1875，计为零时增至 0.675。填零需同网格、同选区 `count`，只填 `count == 0`，在卷积前做。批量处理时两项通过具名 Pipeline 输入。

**串接后的类型。** 绑定器只复用一套执行逻辑。`Post[In, Out]` 的普通返回面是 `Calculator[Out]`，这里的 Calculator 表示公开值类型。用 `ImageTransform(ImagePost[ImageData])` 为 PSF 和自定义图像变换收窄绑定返回类型到 `ImagePlan`，曲线变换同理。`Gini` 的返回面是 `Calculator[float]`，不能再调图像方法。几何适配发生在进入 `.image` 或 `.profile` 时，下游只接收对应的值。

### 扩展作者只实现 process

```python
from dataclasses import dataclass

import numpy as np
from pynbodyext.calculate import ImagePost, ProfilePost, ProfileData
from pynbodyext.plot.image import ImageData

@dataclass(frozen=True)
class FinitePixels(ImagePost[int], name="finite_pixels", version=1):
    def process(self, image: ImageData) -> int:
        return int(np.isfinite(image.data).sum())

@dataclass(frozen=True)
class IsRising(ProfilePost[bool], name="is_rising", version=1):
    def process(self, curve: ProfileData) -> bool:
        y = np.asarray(curve.y)
        return bool(y.size >= 2 and np.isfinite(y).all() and (np.diff(y) > 0).all())

n = FinitePixels().apply(image)
n_job = FinitePixels()(mass.image)
flag = IsRising()(rings["v_circ"].profile)(sim)
```

- 具体子类在所属模块被显式导入时经 `__init_subclass__` 登记候选。它发生在 `@dataclass` 完成之前，配置字段和签名校验推迟到类装饰完成后首次解析。抽象基类跳过，按输入类型、稳定 ID 与版本去重，短名冲突报错。运行进程和回放进程都显式加载可信插件。禁止按配方路径自动导入代码。
- `ImagePost.available()`、`ProfilePost.available()` 提供运行时发现，展示名称、参数、输入条件和返回类型。第三方类可以直接调用，类型检查器认识 `FinitePixels()(...)`。内建快捷方法有显式声明并测试与目录一致。仅靠运行时注册无法让编辑器知道任意新增方法。可选地为插件命名空间生成类型声明，不向所有数组动态添加方法。
- 希望在对象上发现插件时，建议只给扩展留一个 `.post` 入口。插件模块加载后，`image.post.finite_pixels()` 立即求值，`mass.image.post.finite_pixels()` 生成节点。`dir(image.post)` 可列出适用操作。一维对应 `.profile.post`。在首次加载第三方图像后处理时，由上层通过现有视图注册机制安装桥接，保持裸图像包的默认视图。快捷名与插件类必须指向同一操作 ID。
- 现有 `ImageData.register_ops` 用于图像视图，`ImageOp` 是处理记录。都保留，不自动变成可执行插件。交互专用的无稳定 ID 操作不得进入可回放配方。

## 6 · 给统计量和 derived 留出独立扩展点

```python
from pynbodyext.calculate import derived, statistic

@statistic(version=1)
def spread(values):
    return np.ptp(values)

@derived(version=1, requires=("count",), ndim=1, axis="rxy")
def populated(grid, *, minimum: int = 10):
    return grid["count"] >= minimum

r["mass.spread"].plot()
r["populated"].plot()
r[populated(minimum=20)].plot()
```

`@statistic` 负责单箱归约。示例保留输入单位，空箱 NaN，未声明权重就拒绝带权调用。`@derived` 声明几何和依赖，默认配置自动拥有字符串键，带参数调用返回冻结的查询值。旧 `@BinNDResult.derived`、`@Bin1D.derived` 和 `BinStatisticBase` 兼容，旧装饰器继续返回原函数。现有 `Bin1D.derived` 只是转发，不能据此推定旧回调都限定一维。

| 位置 | 改造 |
| --- | --- |
| [注册目录](../../../pynbodyext/calculate/bins/registries.py)与[扩展](../../../pynbodyext/calculate/bins/extensions.py) | 合并默认定义来源。解析、发现、依赖、签名和预检引用同一定义，测试用隔离目录。重复同一定义幂等，名称冲突和 `p16` 等匹配歧义报错 |
| [结果](../../../pynbodyext/calculate/bins/result.py)与[查询服务](../../../pynbodyext/calculate/bins/query.py) | 内建定义下移到 `calculate/bins/builtins/` 的统计、几何、动力学和 Fourier 模块。核心类型就绪后显式加载轻量清单，重依赖延迟到执行。旧 properties 向下复用数值内核。新进程只导入 Bin1D 就能查到内建键 |
| [统计](../../../pynbodyext/calculate/bins/statistics.py)与[SPH](../../../pynbodyext/calculate/bins/sph_render.py) | 保留 `field.transform.stat@weight` 和 `.density`。分开声明单位、权重、空值、批量实现、分块合并、SPH 核。加权求和只乘一次权重和单位。子类不能因继承关系意外启用 SPH |
| [分箱节点](../../../pynbodyext/calculate/bins/nodes.py) | `plan[key]` 仅接收字符串和查询描述，禁用隐式整数序列迭代。活结果继续支持已有子选区和逐箱回调。查询描述须与可调用对象、过滤器分开判定 |
| [后处理](../../../pynbodyext/calculate/nodes/postprocessors.py) | 普通 Post 和绑定适配器位于 nodes，依赖具体分箱几何的 ProfilePost 与 ImagePost 适配器位于 bins。旧 properties 类保留签名并复用纯函数。导入方向由[分层测试](../../../tests/test_package_layers_contract.py)约束 |

### 从键到可回放结果

1. 解析并规范化默认值、参数、算法与依赖版本。按维数、真实 `axis.prop`、几何、单位、粒子列与成员范围检查，循环给出路径。逐箱索引过滤 −1，全选区引力另走显式输入。目录可解释缺输入的原因。
2. `rings[key]` 和多列 `select` 在副本上保留原 `active` 顺序并补齐所需字段，在变换撤销前物化。活结果可以按需测量，但变换已撤销的原始粒子不能冒充当时的参考系。`saved[key]` 只查存档。裸 `rings(sim, store=...)` 命中旧档时可能缺新列，要求某列应写入配方。
3. 缓存包含选区、几何修订、后端设置、规范参数及依赖版本。共用内核的字段整组检查形状与单位后提交，失败不留半组。度量变更同时使子选区与已持有的 SPH 视图失效。默认字段和可选速度分开缓存。
4. 现有 [ValueCodec](../../../pynbodyext/calculate/store/codec.py) 会把独立 BinsArray 编为普通数组。须在普通数组分支前识别有几何的列，给独立列、ProfileData、ImageData 和具名记录做版本化往返。保存所需列、边界、单位、掩码和来源，剥离粒子引用，内部裸数组使用原编码。完整归档遵守 [ADR-025](../../adr/0025-readable-keys-and-bin-values.md)。展示名与 `#2` 后缀不参与身份，旧数组不猜测几何。
5. 在整图预检时检查绑定适配器和操作 ID、版本、依赖。未知插件可保留可读数据，禁止执行。签名不含任意函数或实例。保留语义未变的老键、`bin_query_version=1` 和历史回执。新查询与自定义统计字符串纳入版本和依赖，科学定义变更另开版本。

## 7 · 科学算法迁移清单

| 现有入口 | 拆分建议及必须保留的语义 |
| --- | --- |
| [FourierModes](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/bars.py) | `rxy` 一维派生组，保留精确粒子角、正质量计数、排除轴心、复系数、振幅、相位、物理角和可选的两种速率。`pattern_speed=False` 不读取速度，`m=0` 方向未定义 |
| [ToomreQ](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/dynamics.py) | 分开测示踪族的面密度、运动学和引力源的旋转曲线。同网格默认 Q 是依赖示踪和旋转曲线的单列派生量。恒星用 σR κ/(3.36 G Σ)，气体用声速质量加权 RMS 和 π。轴心计入面密度，排除无定义的径向运动。外部曲线保留 `ToomreQ(..., rotation_curve=curve)`，校验物理上下界、参考系，κ 求导不跨断带 |
| RotationCurve、VelocityAnisotropy | 全选区球质量严格取三维中心半径以内，含首箱内侧未入箱质量。中面法用四个方向的有符号径向力。`vcirc` 的力模和 `enclosed_mass` 的逐箱累积均不可代换。球坐标弥散和 β 只在 `r` 上派生 |
| [SpinProfile](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/spin.py)、[AbundanceProfile](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/abundance.py) | 分箱分支输出角动量向量、元素预算等字段。已知向量间夹角和丰度梯度可后处理。逆行质量分数仍需逐粒子投影。无分箱的积分入口保留 |
| [ProjectedKinematics](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/kinematics.py)、ColumnDensity、GasProjection | 提取网格上的可复用权重、速度矩和投影列。孔径汇总、覆盖率与观测操作放后处理。PSF 联合混合权重和速度分布的前两阶矩，保留低弥散精度 |
| EllipsoidProfile、LensingProfile、FreeFallProfile、ParticleDeposit | 迭代重选成员、内侧额外质量、全局引力、跨单元沉积保留专门的粒子步骤。只有输入完整的部分才转为派生或后处理 |
| ImageClumps、ConditionalDistribution、CoveringFraction | 已是后处理器。先提取共享的输入检查。仍允许惰性字段的旧配方保留原行为。新配方通过预计算或显式适配绑定所需字段，条件分布继续限定可加总的量 |
| PPVCube、ChunkedProfile、RadialTransport | 谱线沉积、分块归并及壳层端点有独立约定。先复用底层归约和几何，光谱折叠、位置速度图、汇总等消费已测产品 |

## 8 · 两种棒测量的内部实现

**将 DehnenBar 做成独立的 PropertyBase。** 它从粒子构建专用的重叠径向剖面，选棒后还需要原粒子。普通 `Bin1D("rxy")` 不作为必要上游。两种方法独立命名，输出带方法标识。

```python
from pynbodyext.properties import DehnenBar

peak = rings.profile.bar(pattern_speed=True)(sim.star)
window = DehnenBar()(sim.star)

if peak.detected:
    print(peak.peak_pattern_speed)
if window.detected:
    print(window.pattern_speed, window.pattern_speed_error)
```


峰值环路径复用 [bar_structure](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/bars.py) 的 m=2、模 π 方位差、断带及最少环数判据。原 `BarStructure(source=FourierModes(...))` 的字段和默认值不变。新 `profile.bar()` 在未检出时返回 `detected=False`。默认只检形态，开启速度时明确输出 `peak_pattern_speed`。

**另建 Dehnen 路径。** [论文附录 A](https://arxiv.org/pdf/2211.00674#page=7)给出加窗统计和误差传播，附录 B 按 A₂ 识别棒区。[参考实现 0.6.3](https://github.com/WalterDehnen/patternSpeed/blob/b869f301ed93d2d0d09ca479dfb2603584e3ab75/patternSpeed.py#L911-L1116) 已改变识别规则。以该实现为数值对照，独立实现，不增加 pandas 运行时依赖。

以下四步为一个 Calculator 内部的可单测函数。仅在请求诊断时保存中间值。若以后有独立复用的需求，可将第二、四步单独暴露为 Post。

1. `analyse_disc` 在指定选区和参考系按 R² 排序，保存重叠窗口的索引区间、物理边界、代表半径、面密度、各模振幅和方向、全样本中位半径及选区与参考系信息。为支持离线选区，还需为每个窗口的候选端点 `j = (i0 + i1) // 2` 保存 `R²[j-1]` 与 `R²[j]`。普通 BinND 每粒子只分配一个箱，不能表示重叠成员。该步骤独立于普通环剖面。分别验证默认方位角 FFT 和 `oldCode=True` 的直接谐波及逐窗标准误。
2. `find_region` 只读窗口表。使用偶数阶振幅的二范数减奇数阶振幅的二范数作为 S，按搜索半径、强度、相位跨度、最少粒子数和径向跨度扩展。Rm 是强度峰半径与区内 ΣRS 峰半径的几何平均。用首末合格窗口的索引中点作为半开区间 `[i0, i1)` 端点，直接用索引差计数，不能把重叠窗口相加。用 `R[i0]` 和 `R[i1-1]` 检查径向跨度。可离线重选区域。
3. `window_moments` 是显式粒子测量，依赖区域，也可直接指定固定区域。校验同一选区、参考系和排序，按选中区间重新取粒子一次。保留参考代码由相邻 R² 推定边界的约定。固定窗下令 `q=(R²−Rm²)/(Re²−Rm²)`，Re 为所在侧的边界，`W=2(1−q)²(1+2q)`。求导时包括 `dW/dt=(dW/dR²)·2(x vx+y vy)`。保存 N、每粒子贡献向量 `(μW, C, S, dC/dt, dS/dt)` 的均值及完整样本协方差。此处 `C+iS=μW exp(i m φ)`，S 为正弦项，与上一步强度分开命名。
4. `propagate_errors` 只读上述统计量。用均值形成 `ψ=atan2(S,C)/m`、`Ω=(C·dS/dt−S·dC/dt)/(m(C²+S²))`。若样本协方差分母为 N−1，均值协方差再除以 N，经雅可比矩阵传播。输出 `detected`、`R0/Rm/R1`、`angle`、`angle_error`、`pattern_speed`、`pattern_speed_error`、`angle_speed_correlation`、方法与版本。分别对应参考端 `psi/psi_e/Om/Om_e/corr`。按 2π/m 等价比较方向，单位明确到 rad 和 km s⁻¹ kpc⁻¹。未检出时不做粒子积分，弱信号、N 不足和零方差需区分未定义量。标准误以固定窗口为条件，不含棒区选择、定心与盘面方向的系统误差。

与 0.6.3 对照时，默认取 m=1…6，主窗口粒子数参数为 4,000 和 32,000，径向步长 0.05 dex，重叠深度 3。搜索范围为 2.4 倍中位半径以内，强度峰值下限 0.1，扩展阈值 0.025，相位跨度上限 10°，棒区最小跨度 0.2 dex 且至少 50,000 个粒子。逐项以[源码默认值](https://github.com/WalterDehnen/patternSpeed/blob/b869f301ed93d2d0d09ca479dfb2603584e3ab75/patternSpeed.py#L288-L300)为准。所有影响结果的配置进入签名，特别是 FFT 与直接谐波路径。以相同窗口对比角度、速率、两项标准误和相关系数，随后再对比自动选区。

[合成对照](handoff.md)中两组速度场的全部现有 Fourier 输出在容差内相同，峰值环均为 10，加窗后分别为 9.939296 和 10.060704。旧剖面无法补出该结果。保存固定窗口的联合统计量后可离线复算同窗速度和误差。换窗或换模需要相应统计量或重新读取粒子。

## 9 · 迁移与验收顺序

1. **先写契约测试并记录评审决定。** 将[交接记录](handoff.md)的双注册表、数密度失效、算法覆盖签名、SPH 子类四例转为失败测试。加入新进程只导入 Bin1D、外部模块注册与 [导入成本](../../../tests/test_bins_import_weight.py) 测试。统一目录，迁出内建定义，避免先移动全部 properties。
2. **打通最短链路。** 先做 `Post` 绑定、类型视图、选列、可移植编码和二维质量图 → PSF → Gini。验证直接求值、构图、存档回读、配方重建四路一致。覆盖方形、非方形、不等宽、掩码、方向和固定种子。加入自定义 ImagePost 和错误输入测试。
3. **打通一维。** 先做 Fourier → 峰值环、单列拟合、多列 ProfilePost。检查同组只测一次、形态无需速度、保存后缺列有明确提示、错轴和断带处理。随后接入 RotationCurve、VelocityAnisotropy、两种现有 Q。按[动力学](../../../tests/test_disc_dynamics.py)和[棒测试](../../../tests/test_bar_modes.py)逐字段对照，另验两组分交换、等弥散与缺组分的 RW 公式。
4. **独立验证 Dehnen。** 对照固定窗有限差分、两条参考实现路径、自动选区、相关系数、反转、未检出与退化情形。真实盘样本另做数值对照。旧峰值环结果不重命名。
5. **逐个迁移。** 保留构造器、导出、旧布局与可重建签名。验证[签名](../../../tests/test_bin_signature.py)、[存档](../../../tests/test_saved_bins.py)、变换清理、[后处理](../../../tests/test_postprocessors.py)及第三方插件升级。公开行为变化运行 `make check` 和 `make test-all`，对比粒子扫描次数、缓存占用与文件大小。删除兼容入口需另行评审。
