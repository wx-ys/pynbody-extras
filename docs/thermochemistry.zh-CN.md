# 气体电离、自屏蔽、分子与冷却

[English](thermochemistry.md) · [测量索引](../pynbodyext/properties/README.zh-CN.md) · [验证报告](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0088/zh-CN.md) · [设计决策](adr/0078-thermochemistry.zh-CN.md)

对约定明确的逐粒子量，如 `gas["mNeutral"]` 或 `gas["temp_ideal"]`，可直接使用[原生气体派生字段](../pynbodyext/snapshots/README.zh-CN.md)。下列计算器负责模型选择、联合校验和配方记录。

先根据已有信息和研究问题选择模型。

| 已有信息 | 测量入口 | 主要限制 |
| --- | --- | --- |
| 物种丰度或带符号的能量变化率 | `GasSpecies` | 需声明归一化方式和速率正负号 |
| 已有中性氢丰度 | `HydrogenPartition` | 中性氢总量本身无法决定其中的分子占比 |
| 密度与动理学温度 | 不提供表格的 `IonizationEquilibrium` | 只考虑原子氢的电离与复合，电子全部来自 H II |
| 平衡表及其所需物理量 | 提供表格的 `IonizationEquilibrium` | 入射谱、丰度模式与屏蔽处方由表格决定 |
| 粒子位置和各物种质量 | `SpeciesBudget` | 球壳以当前原点为中心，不自动挑选晕成员 |

## 从密度和内能开始

下例需要气体字段 `rho`、`mass`、`u`、`xe`、`sfr`、`Z` 和元素质量分数表 `elements`，其中第 0 列是氢。
已有以 K 为单位的动理学温度时，使用 `temperature_field="temp"` 并省略 `electron_abundance`。
默认字段名指输入。计算器不会补造缺失字段，也不向快照写入结果。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import HydrogenPartition, IonizationEquilibrium, SpeciesBudget

atomic = IonizationEquilibrium(
    ("elements", 0), temperature_field=None, thermal_field="u", electron_abundance="xe",
    background="HM12", redshift=2, shielding="rahmati13",
    star_forming_field="sfr", eos_temperature=1e4,
)
split = HydrogenPartition(atomic, molecular="gk11", metallicity="Z", radiation=1, length=100)
plan = Pipeline({"HI": split.field("nHI"), "H2": split.field("nH2"), "mass": SpeciesBudget(split)})
result = plan(gas)
```

单原子理想气体换算为 `T = 2 u μ m_p / (3 k_B)`，
其中 `μ = 4 / (1 + 3 XH + 4 XH xe)`，非氢质量全部视作氦。
输入 `xe` 是模拟中每个氢核对应的自由电子数。分子自由度或热容不同的气体需另行给出动理学温度。
只有原始值没有单位时，才使用 `density_units` 和 `thermal_units`。读取物理字段时沿用快照的单位换算上下文。

正的恒星形成率或布尔标志可以标记使用未分辨多相状态方程（EOS）的单元。
指定 `star_forming_field` 后，遇到这类气体必须提供 `eos_temperature`。
示例用 10⁴ K 代表暖原子相，用于考察模型敏感性。冷组分温度可能低得多。
可排除相关单元、比较多种温度假设，或提供已分辨的温度场。
不提供标志时，模型按真实物理温度或内能处理。用 `eos_replaced` 查看替换位置。
替换过温度的单元不会用有效内能推算冷却时间。

## 理解结果

粒子数组遵循 `sim.gas` 的行序，保留重复索引。`hydrogen_fraction` 可传气体中氢的质量分数常数、
标量字段名或 `("elements", 0)` 这样的列选择。数密度单位为 cm⁻³，粒子中各物种质量的单位为 Msol。
设置 `mass_field=None` 可省略质量。

| 量 | 含义 |
| --- | --- |
| `XH`、`nH`、`mH` | 氢质量占气体质量的比例、氢核数密度 `ρ XH / m_p`、总氢质量 |
| `fNeutral` | 中性氢核占全部氢核的比例，即 `fHI + fH2` |
| `fHI`、`fHII`、`fH2` | `nHI/nH`、`nHII/nH`、`2 nH2/nH` |
| `nNeutral`、`nHI`、`nHII`、`nH2` | 每立方厘米的中性氢核数、原子数、质子数和**分子数** |
| `Xi` 与 `mi` | 物种占气体质量的比例及其在单个粒子中的质量。H₂ 计入两个氢核的质量 |
| `fOVI`、`nOVI` | 气相氧中 O⁵⁺ 的比例及其数密度 `ρ XO fOVI / (A_O m_u)` |
| `electron_abundance`、`ne` | 模型能提供时，分别为 `ne/nH` 和自由电子数密度 |

完整分配满足 `nH = nHI + nHII + 2 nH2` 和 `mH = mHI + mHII + mH2`。
再次加入 `mNeutral` 会重复计入中性部分。原子平衡解的 `HI` 表示分子分配前的全部中性氢，
要测量原子氢视线，应使用分配结果中的 `nHI`。
即使计算温度时输入的 `xe` 不同，纯氢模型仍按 `ne = nHII` 求解。
只有提供气相元素丰度后才会给出金属离子的数密度和质量。若指定总金属丰度，所选气相金属质量之和不能超过总金属质量。氦单独计入。
`atomic_masses` 可覆盖元素质量，以 u 为单位，`m_u = 1.66053906660e-24 g`。

## 原子氢平衡与热速率

无辐射时采用碰撞电离平衡（CIE）的非平凡解。光致电离平衡（PIE）可选择背景，或用 `photo_rate` 显式提供以 s⁻¹ 为单位的速率。
中性比例 `x` 满足 `x [Γ + C(T) nH (1−x)] = α_A(T) nH (1−x)²`。
稳定的二次方程求解形式可以在主要物种比例被舍入为 1 时仍保留痕量物种。

- [Rahmati 等（2013）表 2](https://arxiv.org/abs/1210.7808) 给出 HM01、HM12、FG09 在 z = 0…5 的参数，
  截止能量为 54.4 eV。沿红移对速率的对数和谱平均截面本身做线性插值。
  可指定 `redshift`，也可从快照的尺度因子或红移读取。
- `shielding="rahmati13"` 使用公式 13–14，气体比例取 0.17，标定范围为 z = 1…5。
  自定义入射率需提供 `cross_section`，单位 cm²。在 z = 0 可用 HM01 配合 `"rahmati13_z0"` 调用表 A2 的单独拟合。
  通用拟合用于低红移属于外推。两种拟合都近似中位趋势，在致密环境尤其需要注意散布。
- `local_rate` 在背景衰减后加入已到达气体的局部贡献，不能描述谱硬化或方向性。
  使用表时请选择合适的辐射模型或辐射坐标轴。额外的光致电离率或屏蔽选项会被拒绝。

纯氢模型可用 `heat_per_ionization` 指定每次光致电离的有效热沉积，单位 eV，可传常数或字段。
这会启用原子热速率计算。纯碰撞冷却取零。仅有电离率不能确定光致加热。
激发和自由–自由辐射采用 [Katz 等（1996）表 1](https://arxiv.org/abs/astro-ph/9509107)，
碰撞电离沿用平衡方程中的速率，每次损失 13.6 eV。Case A 复合冷却采用
[Hui 与 Gnedin（1997）](https://academic.oup.com/mnras/article/292/1/27/1182922)。
假定辐射能够逃逸，适用于低密度氢的相应过程。氦、金属、分子、尘埃、康普顿能量交换与辐射俘获需另作处理。

`radiative_cooling` 和 `radiative_heating` 均为非负量，单位 erg g⁻¹ s⁻¹。
两者齐全时，`cooling_rate` 表示冷却减加热，净冷却取正。`heating_rate` 取其相反数的正部。
指定 `thermal_field` 后得到瞬时冷却时标 `cooling_time = u / cooling_rate`，单位 Gyr。
没有净损失或替换过 EOS 温度时为 NaN。

## 提供平衡表

小型数值表会完整进入配方。以下人为构造的数值只用于演示插值。

```python
from pynbodyext.properties import ionization_table, interpolate_ionization

grid = ionization_table(
    {"log_T": [4, 6], "flux": [0.5, 1.5]},
    {"OVI": [[-6, -4], [-3, -1]]}, log_fields=("OVI",),
    extra_units={"flux": "1"}, source="illustrative two-axis grid",
    equilibrium="PIE", background="variable local intensity",
)
sample = interpolate_ionization(grid, T=1e5, flux=1.0)
ions = IonizationEquilibrium(0.7, table=grid, elements={"O": "XO"}, coordinates={"flux": "UV"})
```

即使节点取了以十为底的对数，查询时仍传物理量。按数组维度的顺序提供各轴。
必需的 `T` 以 K 为单位。其他标准坐标为 `nH`（cm⁻³）、红移 `z` 与相对太阳值的金属丰度 `Z`。
粒子的 `metallicity` 是绝对金属质量分数，计算时会除以 `solar_metallicity`（默认 0.0134）。
额外坐标需要显式给出单位，并在粒子端指定字段或常数。请核对原表的丰度和尘埃尺度。

- 每个通道的形状与整个网格一致，只接受有限实数。离子写作 `CIV`、`OVI` 等。
  `log_fields` 指定的通道在节点上存放 log₁₀ 值。要保留精确零值可用线性通道。
- `cooling` 和 `heating` 均为非负值。`rate_basis` 可选 `specific`（erg g⁻¹ s⁻¹）、`volume`（erg cm⁻³ s⁻¹）、
  `nH_squared` 或 `ne_nH`（erg cm³ s⁻¹）。后一种需要提供 `electron_abundance`。
  `interpolate_ionization` 按原来的归一化方式返回线性值。
- 自定义大型 HDF5 表可用 `ionization_table(axes, {"OVI": "ions/O5"}, path=path, source=source, equilibrium="CIE")`。
  数据集必须存储在指定文件内部。若有红移维度，需在轴定义中提供各红移节点。
  [Gnat 与 Sternberg（2007）](https://doi.org/10.1086/509786) 给出无外部辐射、光学薄、低密度、无尘气体的 CIE 表。
  [验证脚本](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0088/validate.py) 演示如何从其电子版数据表计算电荷总量，并使用 `ne_nH` 归一化。

### 公开文件

单独获取并解压所需速率或离子表，在加载前选好模型。所有入口均不下载数据。
按论文和实际文件设置 `background` 与 `shielded`。这两项说明文件采用的物理条件，不会改变文件中的辐射场。

```python
from pynbodyext.properties import load_ionization_table

table = load_ionization_table(
    path, format="hummels17", fields=("HI", "HII", "CIV", "OVI"),
    background="HM12", shielded=False, redshift=0,
)
ions = IonizationEquilibrium(
    ("elements", 0), table=table, elements={"C": ("elements", 2), "O": ("elements", 4)},
    redshift=0, temperature_field="temp",
)
```

| 格式 | 坐标和约定 | 适用范围与验证状态 |
| --- | --- | --- |
| `hummels17` | 每个元素按电离级、log nH、z、log T 排列，保存对数分数，电荷 0 为中性 | [Hummels 等（2017）附录 B](https://doi.org/10.3847/1538-4357/aa7e2d)。实测四份公开文件，含自屏蔽版本。无热速率通道 |
| `ps20` | `Tdep` 维度为 z、log T、log Z、log nH。体密度氢分数、气相离子分数和总电子丰度均取对数 | [Ploeckinger 与 Schaye（2020）表 6](https://arxiv.org/abs/2006.14322) 及[数据](https://doi.org/10.7910/DVN/GR3L5N)。用按论文构造的样本验证了格式，未能取得原始文件做数值验证 |

`ps20` 可请求 `("HI", "HII", "H2", "OVI", "electron_abundance", "cooling", "heating")`，
同时提供 `metallicity`。应选择背景、局部场、宇宙线、尘埃和屏蔽设置合适的版本。
体密度分数对应最后一层。元素质量分数需使用扣除尘埃耗减后的气相丰度。
热速率沿用表格的相对丰度模式。分别在对数空间插值原初组分和金属组分的总量，再在线性空间相加，按 nH² 归一化。
单独提供的 `elements` 不会重新加权热速率。仅零金属丰度使用独立的原初平面。
低于首个富金属节点的正丰度按边界策略处理。

### 边界、开销与重放

默认直接对表中存储的值插值。公开表的分数通常以 log₁₀ 存储。
如果一个角点达到 10⁻³⁰ 之类的数值下限，另一个角点的丰度较高，对数插值可能严重低估中间的痕量离子。
两个建表函数都可选用 `asinh_scale=s`，先对 `asinh(f / s)` 插值，再以 `s sinh(y)` 还原。
`f ≪ s` 时接近线性，`f ≫ s` 时接近对数。变换保留精确零值，不设置丰度下限。
它适用于所有物种分数，包括守恒校正前的氢组，不改变电子丰度和热速率的插值。
`log_fields` 仍指定原始节点的存储约定。

应根据关注的最小离子分数选择尺度。例如关注 10⁻⁶ 以上的离子时，可以试用 `asinh_scale=1e-7`。
请检查[留出节点的检验结果](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0088/zh-CN.md)，并与关闭变换时的结果对照。
更低的分数可能被高估。该尺度记录在计算器配方中，也参与文件缓存的区分。

多线性插值在不同通道间共享权重，默认每批 65,536 个点。
文件读取选定通道及氢守恒所需的同组通道。加载公开表时指定 `redshift` 可只读精确所在的一层或夹住目标值的两层。
实际范围见 `table["axes"]`。只加载一层时，求值仍需对应的 z。

- `bounds="raise"` 拒绝越界。`"clip"` 取边界值，`"nan"` 将相应行标为缺失。后二者都会将越界行标为 `valid=False`。
  若插值对失败节点赋予非零权重，只有 `"nan"` 允许返回缺失值，其他模式会报错。
  物理温度和密度必须为正。只接受有限值的归约需先筛选有效行，避免将缺失气体计为零。
- 完整氢组在节点上的守恒容差为自定义表 5 × 10⁻⁷、经过舍入的公开表 0.02。
  非线性插值可能改变总和，因此程序在返回氢分数前除以插值后的组内总和。
  自定义表可仅提供部分离子。程序不补齐缺失的金属离子，也不重新归一化所选金属离子。
- 所有数据集都必须在指定文件内，包括坐标和失败标记数组。首次绑定读取整个文件计算摘要。
  每个进程最多保留两组网格，按文件身份与时间戳缓存摘要。
  请保持输入文件不变。配方记录绝对路径、SHA-256、坐标轴和物理约定。移动文件后需要重新绑定。
  移走原表后仍可读取已保存的结果、单位和配方。重新计算时会检查文件。

## 分配中性氢

```python
from pynbodyext.properties import HydrogenPartition

stored = HydrogenPartition("neutral", hydrogen_fraction=0.7,
                           molecular="stored", molecular_fraction="molecular")
predicted = HydrogenPartition("neutral", hydrogen_fraction=0.7,
                              molecular="gd14", column="N_neutral", dust_ratio="D_MW",
                              resolution=100, radiation="U_MW")
```

默认 `neutral` 含分子组分。若已有字段只含原子氢，需同时指定 `neutral_basis="atomic"` 和 `molecular="stored"`。
已有分子氢分数始终表示 `2 nH2 / nH`。默认 `molecular="none"` 将中性氢核全部计为原子。
含分子的联合表不能再次分配。从已有中性氢丰度出发时，不再施加电离或屏蔽修正。
各组分分开存储时可能有舍入差异。超额相对于可用氢核数不超过四倍单精度机器精度时，分配时消除超额。超出该容差或在总中性比例为零时给出正分子比例都会报错。拟合分配时直接求较小的组分，在接近饱和时保留痕量 H I 或 H₂。

| 模型 | 输入与假设 |
| --- | --- |
| `gk11` | 不含氦的中性氢核柱密度（cm⁻²）、1000 Å 附近的入射紫外场以及尘气比，后两者相对银河系本地值。也可用路径长度 `length`（pc）乘局部中性氢核数密度估计柱密度 |
| `gd14` | 此外还需物理平均尺度 `resolution`（pc），它可以不同于视线深度 |
| `polzin24` | 总氢核数密度、绝对金属质量分数和局部消光前的紫外场。采用致密气体拟合，太阳金属质量分数取 0.0199。将拟合出的占比用于中性氢总量 |

前两项采用 [Diemer 等（2018）公式 C2–C10](https://arxiv.org/abs/1806.02341) 中的版本。
省略 `dust_ratio` 时用 `metallicity / 0.0134` 估计尘埃丰度。
直接提供投影柱密度可避免假定局部深度。猜测深度、未分辨团块或用热压近似中平面压强都可能主导分子质量的不确定性。
[Polzin 等（2024）公式 1–8](https://arxiv.org/abs/2310.10712) 针对已分辨的致密气体，特别关注低金属丰度。
这里未实现其公式 9 描述的稀薄无屏蔽极限。三种模型均在无尘时取零分子比例。
原初气体的气相成分子过程需要化学网络。

## 同一结果用于多种测量

对于有位置、速度、平滑长度和物理质量的气体视图，可复用上面的 O VI 模型。
视线以 kpc 为单位沿 x 轴延伸，速度通道单位为 km s⁻¹。
将谱线的静止波长和积分截面传给 `SightlineAbsorption` 可生成吸收谱。

```python
from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.properties import ColumnDensity, RadialTransport, Sightline, SpeciesBudget

sky = Bin1D("x", edges=[-10, 0, 10]) @ Bin1D("y", edges=[-10, 0, 10])
oxygen = ions.field("nOVI")
view = Pipeline({
    "shells": SpeciesBudget(ions, [0, 5, 10]),
    "columns": ColumnDensity(sky, oxygen),
    "flow": RadialTransport([0, 5, 10], mass_field=ions.field("mOVI")),
    "line": Sightline([-10, 0, 0], [10, 0, 0], oxygen, velocity_edges=[-500, 0, 500]),
})
replay = CalculatorBase.from_key(view.signature_key)
measurements = replay(gas)
```

本例的位置使用物理 kpc。不带单位的壳层边界和显式投影分箱边界使用当前的位置单位。
若使用共动坐标，先将像素边界换算到该单位。视线端点的无单位数值始终按物理 kpc 解释。
依赖体积的测量使用快照中的 `mass / rho` 换算物理体积。若向模型提供其他字段，确认这些体积对应同一份气体。
各壳层左闭右开。
用 `mOVI` 加权可测量该物种的质量与动能通量，也可在使用总气体质量时指定 `metal_fraction_field=ions.field("XOVI")`。
模型能提供电子和热力学结果时，可将 `model.field("ne")` 及同样方式选出的 `"nH"`、`"temperature"` 和 `"cooling_time"` 传给 `CGMProfile`。
`GasProjection`、`SpectroscopicTemperature` 和 `XRayBands` 也能使用同一组电子密度、氢核密度和温度。
`HaloEquilibrium` 在显式指定 `mean_molecular_weight` 时用所选温度计算气体压强，引力剖面仍计入其他粒子族。
测量柱密度、热气体投影和物种输运时，仅选取气体。
传入模型速率时，`CGMProfile`、`FreeFallProfile` 和 `HaloEquilibrium` 用自身指定的能量字段求冷却时间，排除替换过 EOS 温度的行及 `bounds="nan"` 屏蔽的行。显式截断到表格边界的行仍参与计算，原始速率保持不变。
在接收结果的测量或整条流水线上应用筛选和坐标变换，以保持行对齐。参阅[柱密度与光谱](formation_and_feedback.zh-CN.md)和[热气体](gas_and_histories.zh-CN.md)。
对有稳定身份的快照，可通过标准结果存储保存 `view.run(gas)`。

## 何时需要非平衡计算

纯氢模型的 `hydrogen_relaxation_time` 是电离比例受到微小扰动后，偏差衰减到初始值 1/e 的时间，单位 Gyr。
固定温度、密度和有效光致电离率 Γ，记 `x = nHII/nH`，碰撞电离项的系数为 `c = nH β(T)`，
复合项系数为 `r = nH α(T)`。电子由氢提供时，速率方程为
`dx/dt = (Γ + c x)(1 − x) − r x²`。右侧对 x 求导，在稳定根处取绝对值得到
`sqrt((Γ + c)² + 4 Γ r)`，其倒数即弛豫时间。斜率为零时返回正无穷。
这里将衰减视为给定量。只凭表中的平衡比例，无法推断对应的弛豫时间，也不能将此值用于其他离子。

如果弛豫慢于冷却，气体可能保留先前热状态的影响。即使弛豫很快，辐射突变或激波之后也未必立即达到平衡。

将电离与复合时标同局部温度、密度及入射辐射的变化时标比较。
[Ploeckinger 等（2025）](https://arxiv.org/abs/2506.15773) 将随时间演化的电子丰度与准平衡速率结合。
[Cadiou 等（2025）](https://arxiv.org/abs/2510.05667) 发现复合滞后和具有方向性的局部辐射会改变星系周介质的覆盖率。
[Bromberg 等（2026）](https://arxiv.org/abs/2605.01505) 展示了激波后冷却对预电离的敏感性。

未来的非平衡求解器需要同一气团按时间排序的历史、物理时间步、初始物种丰度、演化中的密度和内能、
元素丰度与混合记录、辐射及衰减历史，还需要反应网络和适合刚性方程的积分器来一致地演化电荷与能量。
单次查表、从不同初态出发的冷却轨迹或增加一个电子丰度坐标均无法提供完整的演化信息。

未来可用[粒子轨迹](gas_and_histories.zh-CN.md)准备历史输入。以 `ParticleSample` 采集所需标量，
用 `particle_trajectories` 对齐，并单独给出物理时间，不能直接把快照号当作时间。
采样中断处需要分段，重新积分时要提供新的初始丰度。气体发生混合或网格细化时，
单元编号不变也不能证明气体来自同一物质团，需采用示踪粒子历史或质量转移记录。
