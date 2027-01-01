# 恒星动力学成分分解

[English](stellar_decomposition.md) · [双快照示例](../examples/stellar_decomposition.py) · [设计](adr/0082-stellar-decomposition.zh-CN.md)

从已经定心并扣除整体速度的星系开始，确保质量范围合理且恒星 ID 唯一。默认使用当前视图的所有质量建势，再分类恒星。标签和概率保存在本次测量结果中。

```python
from pynbodyext import properties as p, viz

f = p.StellarKinematics()(sim)
parts = f.decompose()
print(parts.names, parts.warnings, parts.masses(soft=True))
labels = parts.particle_array(sim)
disk = parts.select(sim, "cold_disk")
```

用 `viz.stellar_overview(parts)` 查看[恒星成分对比图](stellar_maps.zh-CN.md)，将三个轨道坐标平面、已有拟合协方差、正视和侧视密度、视向速度并列显示。只画总图时可直接把 `f` 传给 `viz.stellar_maps`。

使用[自适应势](adaptive_potential.zh-CN.md)时，除 `f.valid` 外还要检查
`f.potential_quality`。即使恒星位置在包围范围内，等能量圆轨道也可能超出范围。
保守筛选可在原有有效性判定之外同时使用两种覆盖标记。

```python
inside = f.in_sample_bounds & f.circle_in_sample_bounds
eligible = f.valid & inside & f.potential_quality["passed"]
```

第二个掩码检查整条匹配圆轨道，包括倾斜轨道的高度极值。没有匹配圆轨道时为假。
如有留出点则用其包围范围。这不能验证局部精度，也不能担保能量曲线上每个插值节点。
设置容差前请查看[解析对照](adaptive_validation.zh-CN.md)。

## 构造可重放的测量

- `sim` 应覆盖星系的全部引力源，包括实际存在的气体和暗物质。用 `selection` 传入针对**当前所有粒子**的布尔向量或筛选器，用 `aperture` 指定含边界的三维恒星孔径。对计算器本身加筛选也会改变建势质量。不要用恒星子视图单独建势。默认实现会拒绝仅含恒星的输入，也会拒绝完全丢掉祖先快照中已有气体族或暗物质族的视图。代码无法推断外晕是否被截掉，也无法判断裁剪范围是否充分。
- 提供带可转换单位的存储字段 `pos`、`vel`、`mass`，以及唯一的整数 `id_field`（默认 `iord`）。只有恒星目标需要速度。要排除风粒子，可指定 `formation_field`，只保留正值。形成膨胀因子对应 `formation_kind="scale_factor"`，宇宙形成时间对应 `"time"`。排除的粒子仍贡献引力。缺少形成字段时留空。
- 统一中心、速度零点和坐标基。裸数使用物理 kpc、km/s 和 Msol。单位换算使用快照的宇宙学上下文。`box_size` 对相对 `center` 的位移应用最小镜像，采用孤立边界建势，不引入周期引力。筛选器读取输入坐标，若要相对指定中心截取球形区域，请用 `aperture`。
- 默认定心后用 Hernquist 基底展开，自动确定尺度，取 `nmax=8, lmax=4`，不强制对称性。若需改变基底或阶数，先统一对整个输入定心、展开周期边界，再传入未单独筛选的势场计算器。只有示踪粒子的快照可以直接传入预先算好的[总势模型](orbits.zh-CN.md)。模型必须使用同一居中展开后的原坐标方向，质量覆盖与势能零点由调用者保证。多个分量相加前须检查质量重复和共同覆盖。

```python
from pynbodyext.filters import FamilyFilter

stars = p.StellarKinematics(
    center=origin, bulk_velocity=bulk, axis=(0, 0, 1),
    box_size=box, aperture="30 kpc", selection=FamilyFilter("star"),
    formation_field="aform", formation_kind="scale_factor",
)
f = stars(sim)
# 对已定心并展开周期边界的星系，也可以指定势场展开参数
field = p.PotentialExpansion(nmax=12, lmax=6, basis="hernquist")
other = p.StellarKinematics(field, nphi=128, aperture="30 kpc")(centred_sim)
```

### 能量和圆度

在该参考系内，`energy = phi + dot(v,v)/2`，单位为 (km/s)²，无穷远处的势为零。比角动量 `j = cross(r,v)`、`jz = dot(j,axis)` 和 `jp = |cross(j,axis)|` 的单位均为 kpc km/s。默认沿束缚恒星质量加权角动量之和取有向法线。当 `spin = |Σ m j| / Σ m |j|` 不高于 `min_spin=0.05` 时，自动法线和投影无定义。查看 `f.poles` 并给出有物理依据的正方向。显式给轴后仍保留弱自转警告。

在垂直于参考轴的每条完整圆环上平均势和径向加速度，定义 `vc² = −R mean(a_R)`、`Ec = mean(phi) + vc²/2`、`jc = R vc`。恒星的能量使用其所在位置的实际势。只在 Ec 和 jc 均严格递增的连续区间做保形三次插值，反解 `Ec(R) = energy`。拒绝多解、跨越覆盖缺口和外推。在明显非对称的场中，它定义的是方位平均势的参考圆，实际场中可能不存在对应的平面圆轨道。

| 字段 | 含义 |
| --- | --- |
| `epsilon` | 带符号的 `jz / jc(E)`，所有内置方法均使用 |
| `jp_over_jc` | `jp / jc(E)` |
| `energy_fraction` | `E / energy_scale`。默认取束缚目标中最低能量的绝对值为分母，可传入固定的正比能量尺度。 |
| `epsilon_local` | 当前位置柱半径处的 `jz / (R vc(R))`。偏心轨道的局部值可能有很大差异。逃逸粒子也可能有该指标。 |
| `reason` | 0 有效，1 势场未覆盖，2 未束缚，3 自动轴过弱，4 无稳定同能量圆轨道，5 圆轨道有歧义。可查 `reasons` 和 `valid`。 |

自动 `radii` 网格从 1024 个对数采样点起步，截在各柱网格的共同覆盖范围内。模型内部平均径向力反转时，`curve` 保留全部给定节点并[增加圆环以分辨小圆轨道角动量](actions.zh-CN.md#求导引半径)。需重新测量旧结果才能用上这项改进。可传入至少两个递增的正半径，以检验收敛或扩大近逃逸粒子的查找范围。默认 `nphi=64`，必须超过保留的最高角阶。不高于角阶两倍时会报 `angular_aliasing`，提示力的诊断可能偏差。倾斜的柱网格可能需要更密采样。检查 `curve`，改变两种采样分辨率，并单独检查引力收敛。保留超出 ±1 的比值。

## 选择估计器

直接调用 `f.decompose(method, **options)`。在图中给 `p.StellarDecomposition` 传入 `source=stars`，把各方法特有的参数放在 `model_options` 中。公共选项是 `weight`、`seed` 和 `min_probability`。只有混合模型支持 `n_components`。估计器按精确 ID 排序后处理，结果恢复原始测量行序。

| 方法 | 判定 | 主要限制 |
| --- | --- | --- |
| `circularity` | 严格高于 `disk_cut=0.7` 为 `disk`，严格低于其负值为 `counter_disk`，其余为 `spheroid`。 | 粗略形态指标，部分顺转暖盘会落在球状成分一侧。参见 [Baucalo 与 Mitrašinović（2025）](https://arxiv.org/abs/2506.20002)。 |
| `poles` | 落在有向轴两端 `cone_angle=30` 度范围内的分别为 `aligned` 和 `opposite`，其他为 `off_axis`。总角动量不高于 jc 的 `min_j=0.05` 倍时归入 `low_j`。 | [Irodotou 与 Thomas（2021）](https://arxiv.org/abs/2009.08483) 的指定轴变体。本文实现用共同参考轴代替天球上极点最密集的方向。即使各向同性，每个锥内平均也有 (1−cos θ)/2 的粒子。 |
| `abadi` | 借鉴 [Abadi 等（2003）](https://arxiv.org/abs/astro-ph/0212282) 的双成分镜像法。将逆转恒星按圆度镜像以构造 `spheroid`，余下的为 `disk`。 | 假定球状成分对称且无净旋转，不区分薄厚盘。 |
| `jehistogram` | 按 [Cristiani 等（2024）第 2.1 节](https://doi.org/10.1051/0004-6361/202451202) 在圆度与归一化能量上联合镜像。默认圆度正负两侧共 100 格，能量 20 格。 | 检查稀疏网格和分箱宽度的影响。 |
| `zana` | 按 [Zana 等（2022）第 2.4 节](https://doi.org/10.1093/mnras/stac1708) 先寻找能量谷，再在两侧分别镜像。对称部分对应 `bulge` 和 `halo`。剩余粒子中圆度高于 `disk_cut=0.7` 的为 `thin_disk`，其他按强、弱束缚归为 `pseudo_bulge` 和 `thick_disk`。 | 没有可用能量谷时，仅保留强束缚侧的三种标签，检查 `no_energy_split`。 |
| `gmm` | 全协方差高斯混合模型，可固定簇数，也可按修正或标准 BIC 选择。按统计簇中心做物理分组。 | 结果取决于初始化、势场、拟合样本和物理阈值。检查搜索记录并比较其他随机种子。 |

### 镜像与能量分区

三种镜像方法都把负圆度和恰为零的粒子分给对称部分。对正圆度粒子，在所在格取负、正两侧的权重比，上限为 1，作为归入对称部分的概率。超出的负侧权重记在 `model["unmatched_weight"]`。顺转残余获得互补概率。将正侧成员随机排序，把各自的权重首尾相接排成圆，在随机旋转的指定比例弧段内选取权重区间中点。等权时严格满足数量配额，非等权时仅在期望上满足权重配额。这些概率描述抽样规则。若星系存在反向旋转盘，镜像所需的对称假设会失效。

`circularity_bins=100` 应为偶数，覆盖 [−1, 1]。联合镜像在 [−1, 0] 上设置 `energy_bins=20` 个能量格。每个轴都有单独的越界格。`ratio_limit` 要求 |ε| 和 jp/jc 严格低于给定值，`zana` 默认取 1.5，其他方法默认关闭。设为 `None` 可保留所有可测比值。

`zana` 可传入负的归一化能量阈值 `energy_cut`，自动搜索则可查看 `model["energy_search"]`。从最低能量到第 90 百分位分 25 格，未找到谷时重试整个能量范围。候选格计数须不高于两个相邻格且严格低于至少一侧，同时严格低于左右距离两格的计数，右侧恒星数须大于 max(1000, 样本数的 1%)。分箱数倍增，上限为限制在 80–400 内的 floor(√N/2)。只保留与上次谷位置相差小于三个当前格宽的谷。本实现加密后出现唯一谷或达到上限即停止，取幸存谷中能量最低的格中心。阈值上的粒子归强束缚侧。寻谷使用粒子数，随后镜像使用指定权重。

### 高斯混合模型

默认拟合 `columns=("epsilon", "jp_over_jc", "energy_fraction")`。可选择非空子集。物理解读时，未参与拟合的坐标取拟合样本的后验加权均值。默认搜索依据 [Du 等（2019）公式 2–3](https://arxiv.org/abs/1909.06063)。设 d 为特征数，K 为高斯数，L 为平均对数似然，N 为有效粒子数。

```text
q = 1 + d + d(d+1)/2
modified BIC per star = −2 L + q K log(N)/N
standard BIC          = −2 N L + (q K − 1) log(N)
```

默认 `criterion="du"` 从 `min_components=2` 搜索至 `max_components=15`。按逐粒子修正 BIC 减去最后 `reference_size=5` 项的均值，选取**首个**差值严格小于 `bic_threshold=0.1` 的 K。`criterion="bic"` 默认从 1 开始，取标准 BIC 最小值。传入 `n_components` 可固定 K。自动候选上限不超过 floor(N/(d+1))，至少为 1。若所有行相同，自动搜索仅拟合一簇。达不到 Du 方法的参考范围时给出 `limited_bic`，在可用候选中按标准 BIC 选择。

默认 `weight="number"` 与按粒子数拟合的论文约定一致。`"mass"` 或测量行序下有限非负的权重向量会启用加权 EM、加权平均对数似然和 Kish 有效样本量 (Σw)²/Σw²，属于加权扩展。零权重行不分类。默认使用全部合格恒星。`fit_limit` 先均匀无放回抽样再加权，记录 `search["fit_ids"]`，并为全部合格行预测。出现 `subsampled_fit` 时应对照全量结果，即使 K 相同，抽样也可能改变标签。

随机种子默认 0。每个 K 使用独立随机流，其他设置和种子相同时，可用固定簇数重放该候选。检查 `search["restart_scores"]`、`restart_iterations`、`restart_converged` 和 `selected_restarts` 以识别局部最优问题。常用 K 下用至多 4096 行做加权距离初始化和六轮硬分配更新。默认 `restarts=3`，协方差对角正则项 `regularization=1e-6`，`batch_size=8192`，`max_iter=300`，平均对数似然容差 `tolerance=1e-4`。当坐标动态范围过大时，从缓存矩切换到中心化差分。`search` 记录各候选的似然、判据、收敛状态和迭代数。搜索中可能包含未收敛候选。遇到 `incomplete_search`、`not_converged` 或 `sparse_cluster` 时应改变设置复测。

每个 K 取平均对数似然最大的那次拟合作为评分依据。选定 K 后，`search["winner"]` 是该次拟合从 0 开始的下标。在低置信度拒分之前，比较各初值与最佳拟合给出的最高概率**物理组**。范围包括拟合子集以外的全部合格恒星。`search` 中的 `restart_agreement` 逐星记录与最佳拟合一致的次数占比，含最佳拟合本身，不合格行记为 NaN。`restart_disagreement` 按初值记录改组的合格恒星数占比。任一占比大于 10% 就标记 `initialization_sensitive`。这只诊断固定 K 时的初值敏感性，不能用于校准概率或估计 K 的不确定性。迭代次数相近时，计算量近似正比于初始化次数。设 `restarts=1` 时两个指标均为 `None`。

默认物理分组采用 [Du 等（2020）的第一种分类](https://arxiv.org/abs/2002.04182)。平均 ε ≥ `cold_cut=0.85` 为 `cold_disk`，低于该值但达到 `warm_cut=0.5` 为 `warm_disk`。其他簇若归一化能量 ≤ `energy_cut=-0.75` 则为 `bulge`，否则为 `halo`。可选 `counter_cut=-0.5` 将均值不高于该阈值的簇单独分为 `counter_disk`。先**合计同一组内各高斯簇的概率**，再选概率最大的物理组。允许某组质量为零。`model["groups"]` 给出每个统计簇对应的 `names` 列号。

## 读取结果并复用已有测量

- `parts.ids` 为唯一整数。`parts.labels` 是 `parts.names` 的列号，或 −1。`parts.statuses` 可将 `status` 解码为已分类、特征无效、权重为零、概率过低、外部规则未给出归属或超出比例阈值。`cluster_labels` 与 `cluster_probabilities` 使用高斯簇编号。不同拟合的统计簇不可直接按编号对齐。
- `probabilities` 的形状为 (N, C)，全零行表示未提出归属。`assigned_probability` 对应所提议的硬标签，镜像法中该标签可来自随机抽样。`entropy` 为以自然对数计算的未归一化分类熵。指定正的 `min_probability` 时，低于阈值的硬标签被拒绝。`masses()` 将这部分质量记为 `unclassified`。`masses(soft=True)` 保留其概率，仅把全零行视为未分类。两者均按恒星实际质量计算，单位为 Msol。条件概率和熵都无法衡量势场与模型选择带来的不确定性。
- `parts.particle_array(sim)` 按恒星 ID 对齐，返回独立的无量纲整数数组。−2 表示其他族或未测量的行。传入成分名称可取概率，目标之外为 NaN。`unclassified` 的概率表示没有归属提议。`mask` 和 `select` 默认按硬标签筛选，指定正的 `probability` 时按概率下限筛选。仅适用于同一观测、同一 ID 命名空间的视图。不会安装全局派生数组。
- 对筛选后的活动视图做测量时，使用的是**该视图的坐标系**。仅给 `StellarKinematics` 传入中心、整体速度或法线，原快照保持不变。若需在指定盘面内计算柱坐标剖面，对整个计算图（含引力源）应用相同变换。下面假定输入已按物理 kpc 定心，已扣除整体速度，z 沿参考自转方向，并有恒星的 `age` 与 `metals` 字段。

```python
from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline, ValueCodec
from pynbodyext.filters import StellarComponent

kin = p.StellarKinematics(axis=(0, 0, 1))
plan = p.StellarDecomposition(
    source=kin, weight="mass", min_probability=0.65, seed=13,
    model_options={"counter_cut": -0.5, "restarts": 2},
)
cut = StellarComponent("cold_disk", source=plan)
bins = Bin1D("rxy", edges=[0, 2, 4, 8, 16])
graph = Pipeline({
    "members": plan,
    "mass": p.ParamSum("mass").filter(cut),
    "shape": p.InertiaTensor().filter(cut),
    "density": p.VolumeDensity("4 kpc").filter(cut),
    "spin": p.SpinProfile([0, 0, 1], component=cut, bins=bins),
    "modes": p.FourierModes(bins, modes=(2,), pattern_speed=False).filter(cut),
})
out = graph(sim)
disk = out["members"].select(sim, "cold_disk")
if len(disk):
    profile = bins(disk)
    age, metals = profile["age.mean@mass"], profile["metals.mean@mass"]
replay = CalculatorBase.from_key(graph.signature_key)
codec = ValueCodec(portable_only=True)
restored = codec.decode(codec.encode(out["members"]))
alternate = restored.features.decompose("gmm", seed=5, counter_cut=-0.5)
check = p.compare_components(restored, alternate)
```

对于要求非空样本的测量，先检查筛选结果的粒子数。图中公共上游计算会复用。长期保存可使用已有结果存储或 Study。用 JSON 重放时先编码再写入，读取后解码，见[示例](../examples/stellar_decomposition.py)。

要引入独立分类规则，使用 `f.with_membership(names, P, rule="my-rule-v1")`。给出测量行序下的非负实矩阵，各行和为 1 或 0，无效行必须为零。选择最大项，并列时取靠前的列。若需要从配方重新计算，在声明式 `PostprocessorBase` 中实现 `process(value)`，返回 `value.with_membership(...)`，并把所有参数纳入配方。单独保存规则名不会保存可执行代码。

## 复杂星系的适用性诊断

同时检查 `f.warnings` 和 `parts.warnings`，注意各指标的分母。按有效恒星的质量加权，当全局 |A₂| 高于 0.2、ε < −0.5 占比超过 10%、jp/jc > 0.5 占比超过 20%、径向动能分数 > 0.5 占比超过 20%，或 |ε| > 1.01 占比超过 2% 时分别发出提示。`force_scatter_p90` 和 `vertical_force_p90` 分别测量环上平面内残差与法向加速度的均方根相对平均向心加速度的比值，在恒星匹配半径上取第 90 百分位，高于 0.1 时提示。这些是需要进行敏感性检查的经验阈值。

- **反向旋转盘或弱自转。** `poles` 的张量由束缚恒星单位角动量向量的外积质量加权得到，排除径向和零质量行。检查覆盖率、降序特征值以及两端 30 度内的质量占比。最大特征值简并时无唯一主轴。主方向的正负号仅供显示。`opposed_poles` 要求两端占比都达到 20%。可用 `poles` 法或单独的逆转高斯组比较两个方向。各向同性系统也可能有很大的逆转质量。
- **棒和偏心轨道。** 全局 A₂ 可能漏掉局部棒，也可能仅反映拉长的分布。检查随半径变化的 m=2 振幅和相位、引力残差及轨道诊断。可用 `f.orbits(f.ids[f.valid][:8], dt=0.5, steps=4096, method="dop853").frequency_map()` 在所存势场中积分，步长单位为 Myr。先按[轨道指南](orbits.zh-CN.md)检查积分结果。查看 `max_relative_error` 并收紧容差复测。默认蛙跳法的固定步长必须能解析最快的近心运动，可将步长减半、步数加倍检查收敛。对旋转模型，在相容的 z 轴坐标系传入独立测得的图样速度，比较不同时间窗、频率与漂移。冻结势无法追踪棒本身的演化。高斯簇没有轨道族含义。参见 [Silva-Castro 等（2026）](https://doi.org/10.1093/mnras/stag1734)。
- **倾角和模型敏感性。** 检查径向自转剖面，改变法线，对比孔径和引力分辨率，并改变种子、分箱、簇数和权重复测。`compare_components` 把同一时刻的差异计为重新分类。相同的 K 不能保证归属稳定。

### 局部二阶谐波

外盘会稀释很强的内部信号。`f.m2_profiles` 与 `FourierModes` 共用谐波计算，分别划分 16 和 32 个等宽柱环。范围从零到有效恒星三维半质量半径的两倍，半质量半径取累计质量首次达到一半的位置。包含最外缘，其他共享边界归外侧环。角度使用 `AlignVec` 盘面约定。仅计入正质量、有效且不在轴上的恒星。每环至少需 100 颗星且有效数 (Σm)²/Σm² ≥ 50。样本不足时振幅和角度记 NaN。

至少三个相邻环满足采样要求才认为该网格可用。范围内合格恒星不足 300 颗或半质量半径为零时返回空元组。若有有效恒星但任一网格不可用，会提示 `m2_underresolved`。从峰值向两侧搜索，要求至少三个连续环的 |A₂| ≥ 0.2，且方向角与峰值环相差不超过 10°，角度按 180° 周期比较。任一网格检出就提示 `coherent_m2`，两个可用网格结论不同则提示 `m2_grid_sensitive`。这些诊断不参与分类。相干区外沿受范围、样本和阈值影响，潮汐和旋臂结构也可能通过。

```python
for rings in f.m2_profiles:
    baseline = rings["coherence"]
    tighter = p.bar_structure(rings, min_amplitude=0.3, phase_tolerance_deg=5, min_bins=3)
    print(len(rings["count"]), rings["resolved"], baseline["detected"], tighter["detected"])
```

若需换样本或孔径，可将所有环带测量放进同一个 `Pipeline` 共用一次定向。依次调用各自带旋转的独立属性可能累积旋转。对照时使用已保存的边界和同一物理坐标系。用舍入值重建边界或重复旋转会改变边界粒子的归属。

## 沿分支跟踪

```python
# early 和 late 是快照 8 和 9 对应的 StellarComponents
times = {8: 5.0, 9: 5.2}
h = p.component_history({8: early, 9: late}, times_gyr=times)
step = h.intervals[0]
if step is not None:
    candidates = step.ids_for("candidate")
    if step.restart_agreement is not None:
        unanimous = step.ids_for("candidate", min_agreement=1.0)
    refits = step.mass_after_by_state[step.states.index("reclassified")]
# 对已注册且已处于分析坐标系的分支
table = tree.study(calculations={"parts": plan}).run()
table.save("stellar-study.json")
history = p.component_history(table, "parts", times_gyr=branch_times)
```

形成坐标若为膨胀因子，还须传入 `scale_factors`。整个分支使用同一套 ID 和测量约定。`None` 断开时间轴，`max_snapshot_gap` 限制快照间隔，`refs` 保留固定的 Study 回执。硬分类和期望质量表按名称并集排列，最后一列为 `unclassified`。某方法没有的成分名分配质量为零。缺测时刻为 NaN。解读变化前先确认物理定义可比。`epoch_info` 保留各帧设置、参考轴、能量尺度和警告。可用 `codec.encode(h)` 保存完整时间轴，`codec.decode(...)` 恢复。若需重新拟合恒星，应同时保留源结果。

跨越缺帧再次出现的 ID 也须核对整条记录。形成时刻晚于首次观测或同一 ID 的形成记录互相冲突时，历史无效。时间和尺度因子必须指向同一观测区间。

每个区间的 `mass_before` 行和加 `missing_mass` 应恢复前一帧各组质量，`mass_after` 列和加 `birth_mass` 和 `entered_mass` 应恢复后一帧各组质量。共同恒星分别取两端测得的质量。新生要求前一帧缺席且形成坐标位于（前一帧，后一帧]。单精度形成字段会先按原始单位对时钟舍入再比较。未定年或更早形成的新进入者可能刚越过选区边界。缺失无法证明粒子消失。同一形成坐标下，共同 ID 的形成时间矛盾会触发错误。

`states` 对应 `count_by_state`、`mass_before_by_state` 和 `mass_after_by_state` 的第一维。共同 ID 任一端未分类则为 `unclassified`，两端已分类且同名则为 `stable`。把早期高斯模型、圆度阈值或双锥规则应用于后期的归一化坐标。若标签改变而固定规则仍给出旧标签，则为 `reclassified`。固定规则也给出新标签时为 `candidate`，仍可能受轨道相位、势场、孔径和能量归一化影响。固定规则给出第三种判定、方法改变或轴倾角超过 `max_axis_tilt=30` 度时，变化归为 `ambiguous`。对依赖样本的镜像法和外部规则，只有特征坐标不变时才判断为纯重新分类。可用 `confirmed_transfers={(8, 9): ids}` 标注经独立证据核实的合格变化。仅凭标签不会确认物理转移。

比较前，在原先给出归属提议的行上重放已存的固定决策。物理组概率、统计簇责任度或最大概率标签不一致时终止比较。此检查不会重新选择模型。当两端都做过多次混合模型初始化时，`step.restart_agreement` 给出每颗共同恒星两端较小的一致率，任一端不合格就记 NaN。缺少任一端的诊断时整个字段为 `None`。`ids_for(..., min_agreement=1)` 只保留在每个时刻内部各次拟合均同意其物理标签的 ID，原始收支表保持不变。`epoch_info` 也记录最佳拟合下标与各次不一致率。一致率只检验初值敏感性。

统计簇以每个共同 ID 两端质量的较小值为权重，求共享硬分配质量最大的一对一匹配。`cluster_match` 中 −1 表示无匹配。若一对簇的共享质量未同时超过双方各自重叠总质量的一半，`cluster_ambiguous` 会提示，常见于分裂、合并和并列。将 `cluster_overlap` 与物理名称分开检查。

## 复现实验

```sh
uv run --no-sync python examples/stellar_decomposition.py
uv run --no-sync python -m pytest -q tests/test_stellar_features.py tests/test_stellar_estimators.py tests/test_stellar_history.py tests/test_stellar_workflow.py
uv run --no-sync python benchmarks/compare/stellar_decomposition.py --particles 20000 --repeats 3 --auto
```

基准使用解析单极势、独立指定的角动量、中心化 EM 对照，以及硬分类和期望质量守恒检查。对照数值残差、耗时和内存。耗时和高斯簇数都依赖样本。增加粒子数无法消除势场模型本身的偏差。
