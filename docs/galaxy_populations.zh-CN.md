# 比较星系样本

[English](galaxy_populations.md) · [物理量测量](../pynbodyext/properties/README.zh-CN.md)

粒子级测量可以直接在当前视图上执行，也可以放入 `Pipeline`、筛选器和变换中。样本级函数使用对齐的数组、离线 `StudyTable` 或粒子轨迹。先按唯一对象测量，再按匹配记录还原重复使用的对照。以下数值是可运行的演示输入。

## 抽样、环境与恒星形成

以下例子按恒星质量分层，从每层三个对象中选两个。入选概率为 2/3，逆概率权重为 1.5。每箱宽 1 dex，在假设的 1,000 共动 Mpc³ 有效体积内，数密度为每 dex 0.003 Mpc⁻³。

```python
import numpy as np
from pynbodyext.properties import (
    conditional_percentiles, mass_function, match_controls, neighbour_environment,
    star_forming_sequence, stratified_sample,
)

mass = np.array([1, 1.1, 1.2, 10, 12, 15]) * 1e9
sfr = np.array([0.0, 1.1, 1.2, 0.1, 12, 15])
log_m = np.log10(mass)
edges = [9, 10, 11]
sample = stratified_sample(log_m, edges, per_bin=2, seed=17)
mf = mass_function(mass[sample.indices], edges, weights=sample.weights, volume_mpc3=1000)
np.testing.assert_allclose(mf.density, [0.003, 0.003])

pairs = match_controls(
    {"logM": log_m, "central": [1, 1, 0, 1, 1, 0], "sfr": sfr},
    targets=[0, 3], controls=[1, 2, 4, 5],
    scales={"logM": 0.1}, calipers={"logM": 0.15}, exact=("central",),
    limits={"sfr": (1, None)}, reuse=False,
)
assert [p.control for p in pairs] == [1, 4]

pos = np.zeros((6, 3))
pos[:, 0] = [0.1, 9.9, 2, 3, 4, 5]
env = neighbour_environment(pos, mass, boxsize=10, radius=0.3, targets=[0, 3])
assert env.nearest_more_massive[0] == 1
np.testing.assert_array_equal(env.count, [1, 0])
summary = conditional_percentiles(log_m, sfr, edges)
seq = star_forming_sequence(mass, sfr, edges, reference=sfr >= 1, min_count=2)
np.testing.assert_allclose(summary.values[1], [1.1, 12])
np.testing.assert_allclose(seq.quenched_fraction, [1/3, 1/3])
```

- **选择样本**　质量函数输入线性质量（裸数按 M☉）和 log₁₀(M/M☉) 边界。各箱左闭右开，末箱包含最右端。密度使用实际箱宽和权重，`counts` 保留未加权数目。缺失、零质量和超出范围分开计数。只有完整体积样本或已知抽样概率的子样本才能据此估计母样本数密度。调用方提供有效共动体积。
- **匹配对照**　`targets` 和 `controls` 是同一表的行号或布尔掩码。`exact` 要求类别相同，`limits` 限制候选，`calipers` 限制各列绝对差，边界均包含在内。差值取对照减目标，除以各列尺度后计算欧氏距离。并列时取原表中靠前的行。`method="random"` 在合格候选中均匀抽取。`reuse=False` 按目标次序分配。每个目标成功匹配的权重之和为 1，未填满的名额有原因且权重为零。不要用待比较的结果变量匹配。上例的 SFR 下限仅演示如何定义候选群体。
- **周期邻域**　用同一快照、立方盒和统一空间单位，按需用 `neighbours` 单独选参考样本。`ids=table.objects` 可保留原始身份。仅排除自身，同位置的不同对象计入。默认返回三维 D₃、D₅、D₁₀。指定 `sightline_axis=2, half_depth=1.0` 后先限制周期视线距离，再用横向距离。最近的质量更大者可在孔径外。孔径内最大伴星系与目标质量比达到 `isolation_ratio` 时，目标不孤立。空孔径返回 NaN 质量比和孤立标记。邻居不足时参考 `available`。输入目录须覆盖目标周围的搜索区域。
- **解释主序偏移**　使用相同口径和时间窗的恒星质量与 SFR。每个质量箱内取参考样本中正 SFR 对象的 log₁₀(sSFR / yr⁻¹) 中位数，目标减去该值即 `offset_dex`。省略参考掩码时纳入所有正 SFR 对象。默认严格低于 −1 dex 判为淬火。在已标定的箱内，真实零 SFR 对应负无穷。缺测、零质量或参考对象不足时返回 NaN，不进入淬火比例分母。

## 形状、旋转与化学丰度剖面

先把星系中心移到原点并扣除系统速度。以下示例的恒星轴比为 2/3 和 1/3。气体的 [O/H] 每 kpc 下降 0.1 dex，取 4.90×10⁻⁴ 为演示用的太阳 O/H 数目比。

```python
import numpy as np
import pynbody
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.properties import (
    AbundanceProfile, EllipsoidProfile, KappaCo, RadialTransport, stack_profiles,
)

sim = pynbody.new(star=6, gas=3)
sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
sim["mass"][:] = 1
xyz = np.diag([3.0, 2.0, 1.0])
sim.star["pos"][:] = np.vstack([xyz, -xyz])
sim.star["vel"][:] = np.cross([0, 0, 1], np.asarray(sim.star["pos"]))
stars = Pipeline({
    "shape": EllipsoidProfile(Bin1D("r", edges=[0, 4]), min_particles=6),
    "kappa": KappaCo(reference=(0, 0, 1)),
})(sim.star)
np.testing.assert_allclose(stars["shape"]["c_over_a"], [1/3])
np.testing.assert_allclose(stars["kappa"], 1)

gas = sim.gas
gas["x"][:] = [0.5, 1.5, 2.5]
gas["vx"][:] = [10, 0, -10]
gas["H"] = np.full(3, 0.75)
gas["O"] = 0.75 * (15.999 / 1.008) * 4.90e-4 * 10.0**np.array([0, -0.1, -0.2])
bounds = [0, 1, 2, 3]
bins = Bin1D("r", edges=bounds, include_rightmost=False)
gas_result = Pipeline({
    "oxygen": AbundanceProfile("O", "H", bins=bins, solar_ratio=4.90e-4),
    "flux": RadialTransport(bounds, metal_fraction_field="O"),
})(gas)
profile = gas_result["oxygen"]
np.testing.assert_allclose(profile["gradient_dex_per_kpc"], -0.1)
stack = stack_profiles([profile, None], "relative_abundance", scales_kpc=[3, 3])
np.testing.assert_allclose(stack.values[1], [0, -0.1, -0.2], atol=1e-14)
np.testing.assert_array_equal(stack.counts, [1, 1, 1])
```

`EllipsoidProfile` 从球壳开始，反复选择正质量粒子并对质量加权坐标做奇异值分解。`shell="major"` 固定长半轴，`shell="volume"` 固定等体积球半径。各壳独立拟合，可能重叠。轴比和形状矩阵同时稳定才判为收敛。检查 `count`、`iterations` 和 `converged`。欠采样或未收敛时轴比为 NaN，简并方向对应的主轴列也为 NaN。

`KappaCo` 的分子为顺行粒子的 Σ m vφ²，分母为全部粒子的 Σ m |v|²。轴上粒子只进分母，总动能为零时返回 NaN。可传入 `AngMomVec()` 作为参考，方向必须非零。

`AbundanceProfile` 读取元素质量分数。数目比为 Σ(w X) / Σ(w Y) × Aᵧ/Aₓ。默认按质量加权，另可选择非负的 `weight_field`。元素总质量始终使用粒子质量。分母为零时比值缺失，分子为零且分母为正时比值为零。对数只在正比值时定义。`log_abundance` 为 12 + log₁₀(X/Y)，指定太阳**数目比**后 `relative_abundance` 为 [X/Y]。将字段换成 `"Mg", "Fe"` 或 `"Fe", "H"` 并提供对应太阳比即可测量 [Mg/Fe] 或 [Fe/H]。自定义字段用 `atomic_masses=(A_X, A_Y)` 指定原子量。

省略 `bins` 得到积分丰度。梯度对 `fit_range_kpc` 内有效箱中心等权线性拟合，至少需要两个不同半径。若有来源字段，例 `source_fields=("O_II", "O_Ia")`，每个字段表示该来源的氧质量占粒子总质量的比例。`source_mass` 与 `source_fraction` 分别给出各来源氧质量及其占氧总质量的比例。允许只给部分来源，逐粒子校验总和。氧输运沿用 `RadialTransport` 的 `metal_mass_flux`，向外为正。

两项原子质量标定都必须有效。`ChemicalEvolution` 使用同一母体质量下互不重叠的元素分数。若提供总金属分数 Z，每颗粒子都要满足 Fe + O ≤ Z 和 H + Z ≤ 1。未提供 Z 时检查 H + Fe + O ≤ 1。允许存在未测的其他元素。即使用同一太阳参考，逐粒对数的质量加权均值也可能与合计数目比的对数不同。详见[ADR-101](adr/0101-crossings-and-feedback.zh-CN.md)。

## 按质量叠加剖面

每条剖面提供自己的宇宙学换算信息。`stack_profiles` 从首个可用字段的单位中
去除 `a` 和 `h` 因子，各行分别换到这个物理单位后再汇总。a = 0.5 时的
2 a kpc 和 a = 1 时的 1 a kpc 合并得到中位数 1 kpc。若即将释放快照，
请在换算信息仍可用时先将字段转成物理单位。

可用 `stack_profiles(table, "mass.sum", label="profile", mass="M", log_edges=[9, 10, 11])` 处理已回读的 Study。结果维度依次为分位数、质量箱、半径箱和剩余分量。`mass_counts` 包含有质量但缺剖面的对象，`counts` 只数每个位置的有效值，`refs` 保留原表顺序。各对象等权。普通数组用线性质量替代列名，缺少的剖面填 `None`。

`scales_kpc` 可传各自的 R₂₀₀。归一化后边界须相同，或通过 `coarsen_to` 指定各网格共有的边界。合箱默认对可加总量求和。对线性加权均值需用 `weight_field` 提供原各箱的权重总量，先分别合并分子分母。例如温度按质量加权时，先算 Σ(MT)/ΣM，再对不同星系取分位数。对数丰度或比值须由合并后的元素总量重算。程序拒绝切开原箱。请统一参考系、选择口径与字段定义。

## 主支组装与首次落入

下例接收带主支时间轴的离线表。表中 `M` 为质量，`pos` 为同帧测量，`sample` 来自 `ParticleSample(ids, fields={"thermal": "K"})`。时间和半径均可按快照编号提供，采用 Gyr 与物理 kpc。各帧使用一致的晕中心定义和稳定的粒子或示踪粒子身份。

```python
from pynbodyext.properties import assembly_history, first_infall, particle_trajectories

def analyse_branch(table, times_gyr, r200_kpc):
    growth = assembly_history(table, "M", times_gyr=times_gyr, at_peak=("pos",))
    tracks = particle_trajectories(table, "sample")
    entries = first_infall(
        tracks, r200_kpc, times_gyr=times_gyr, inner_fraction=0.15,
        temperature_field="thermal",
    )
    return growth, entries
```

`growth.peak` 是最早达到观测峰值的快照和子晕编号。`growth.at_peak["pos"]` 保留原始单元格与结果引用。`growth.assembly.bounds_gyr` 夹住首次达到峰值 50% 的时刻。这个量包含吸积质量，与恒星出生时间含义不同。检查 `coverage_reason` 识别可能影响观测峰值的缺口。

首次落入要求距离严格小于该帧半径，边界增长也可能导致落入。初帧已进入只有时间上界，始终未进入只有下界。默认相邻快照编号差大于 1 或粒子缺失会限制首次穿越的判定。只有两次进入均可定位时才返回延迟范围，假定相邻采样之间没有未观测到的来回穿越。`tmax_k` 和 `tmax_snapshot` 取外边界首次内侧采样前的最高测得温度和对应快照，可提供 `sfr_field` 排除正在形成恒星的气体。
