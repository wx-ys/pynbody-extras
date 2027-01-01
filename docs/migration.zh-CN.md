# 测量恒星径向迁移

[English](migration.md) · [作用量与导引中心](actions.zh-CN.md) · [恒星测量](stellar_decomposition.zh-CN.md) · [对照实验](../examples/actions_and_migration.py)

## 从已知扰动开始

在仓库根目录运行 `uv run --no-sync python examples/actions_and_migration.py`。实验积分 32 颗恒星的轨道，持续 250 Myr。第二次观测时，给其中四颗施加 12 km/s 的正方位速度增量，将参考质量增加 15%，一颗星离开样本，另有一颗新形成的恒星。原点和静止参考速度也发生变化。脚本读回测量结果，检查其余匹配恒星在**原始势**下的作用量与导引半径是否守恒。

```python
import numpy as np
from examples.actions_and_migration import measure

h = measure()
step = h.compare(10, 11)
control = step.shared_ids >= 4
print(step.missing_ids, step.birth_ids, step.entered_ids)
print(step.delta("guiding_radius")[control])
print(step.delta("guiding_radius", "potential_effect")[control])
print(step.matrix().probability("mass_before"))
assert step.budget().matched.count == 31
```

用 `delta("radius")` 查看实际位移，`delta("guiding_radius")` 查看参考圆轨道的移动，`delta("lz")` 查看带符号的比角动量，`delta("jr")`、`delta("jz")` 查看径向和垂直振荡的作用量变化。即使作用量恒定，恒星的半径也会改变。在共转处，恒星可以交换角动量而只增加很少的随机运动（[Sellwood 与 Binney，2002](https://arxiv.org/abs/astro-ph/0203510)）。轨道振荡和导引中心变化的区分参见 [Halle 等（2015）](https://arxiv.org/abs/1501.00664)。应保留 $L_z$ 的符号。顺逆行反转时导引半径可能不变。

端点的角动量同号也可能漏掉两次快照之间的短暂逆行。有可控轨道时，缩短积分步长并加密输出，重复检验。在图案速度 $\Omega_p$ 不变的刚性旋转场中，可在同一惯性系、统一单位下同时检查 Jacobi 积分 $E-\Omega_p L_z$ 与[力矩积分](torque.zh-CN.md) $\Delta L_z=\int (x a_y-y a_x)\,dt$。除群体均方根外，还要检查近心处的最大偏差。一次分辨不足的近心通过就可能改变后续时刻的作用量有效性。此实验吻合仍无法还原中心、极轴和势场均在演化的模拟中的力矩史。

### 迁移方向会随参考改变吗

固定参考轴和势，在同一条严格递增的圆轨道分支上，单颗恒星的 $R_g$ 增大当且仅当 $|L_z|$ 增大。反函数可能是非线性的，因此向内和向外变化的相对大小及群体平均值仍会随曲线改变。若允许参考圆速度随时间改变，即使对同一颗恒星，两种比较也可能给出相反的迁移方向。

```python
from pynbodyext.properties import guiding_centre

def radius_at(v_phi, v_c):
    curve = {"radius": [2., 5., 9.], "v_circ": [v_c] * 3}
    g = guiding_centre(curve, [5., 0., 0.], [0., v_phi, 0.])
    assert g.valid[0] and not g.circularity_valid[0]
    return float(g.guiding_radius[0])

r0 = radius_at(200., 200.)
fixed_change = radius_at(204., 200.) - r0
epoch_change = radius_at(204., 210.) - r0
assert fixed_change > 0 > epoch_change
assert radius_at(-200., 200.) == r0
```

沿用初始的平坦旋转曲线，导引半径增加 0.100 kpc。改用新曲线后，导引半径减少约 0.143 kpc。在平滑稳定的分支上，对 $J_c(R_g)=|L_z|$ 做一阶微扰可得

$$
\frac{\delta R_g}{R_g}\simeq
\frac{\delta |L_z|/|L_z|-\delta v_c(R_g)/v_c(R_g)}{s},\qquad
s=\left.\frac{d\ln J_c}{d\ln R}\right|_{R_g}
=\frac{\kappa^2}{2\Omega^2}.
$$

圆速度的扰动在**原导引半径**处计算。斜率很小时，测量和势场误差都会放大。先检查[分支与网格分辨率](actions.zh-CN.md)。接近转折点、跨越空缺或角动量分辨不足时，线性估计可能失效，应直接比较有效解，并报告有多少目标失去支持。

## 提供各时刻的测量

用 `p` 表示 `pynbodyext.properties`。下例接受从快照号到 `StellarKinematics` 或恒星分解结果的映射。也可以传入沿分支记录的 `StudyTable`，用 `label` 指定列名。`h.refs` 保留原始结果凭证。脱离存储前应先读出对应的固定版本。

```python
from pynbodyext import properties as p

def history(source, times, anchor, *, scales=None, rotations=None, label=None):
    return p.radial_migration(
        source, label, times_gyr=times, scale_factors=scales,
        reference=anchor, orientations=rotations, symmetrize=True,
        edges=[0, 2, 4, 6, 8, 10, 12, 16, 20],
    )
```

* 统一 ID 的命名空间。快照号和宇宙时刻（Gyr）要严格递增。若以膨胀因子记录形成日期，还要提供各帧的尺度因子。存储和筛选过程均保留整数 ID。测量时依据形成字段排除风粒子或未形成的粒子。同一 ID 重新出现时不能改变出生日期。
* 也可传入 `ParticleTrajectories`，需要物理位置、速度和 `mass` 字段，另可提供 `formation`（Gyr）或 `aform`。在 `track_frames[s]` 中提供 `potential`、`axis`、`center`、`bulk_velocity` 和可选的物理 `box_size`。新版 `ParticleSample` 在堆叠时保留单精度字段的换算比例。对于没有这项记录的旧版升精度字段，在相应帧中用 `formation_single_unit` 指明原始时间单位（例如 `Myr`），尺度因子则写 `"1"`。数值必须能在该精度下往返还原。原始双精度数据请省略。此方式只追踪指定目标。在末帧选定的 ID 无法衡量早期样本的全部损失。
* 每个模型使用各自已经定心的坐标。物理位置和速度的单位为 kpc 和 km/s。`orientations[s]` 为将输入坐标的**列向量**变换到共同惯性轴的正旋转矩阵。默认单位矩阵。若输入速度已在旋转系中，应先还原惯性速度。仅旋转坐标轴无法扣除旋转系的速度项。应统一有向自旋、孔径、静止速度和定心方法。检查自旋方向的一致程度，并用不同中心和孔径重复测量。
* `reference` 选择一个已测时刻，默认第一个。也可以直接提供共同坐标中已定心的 `PotentialModel` 和可选的 `reference_axis`。所有圆速度曲线共用 `radii`（kpc），它的分辨率与输出矩阵的 `edges` 不同。`symmetrize=True` 显式投影非轴对称模型。投影后的势去除了方位力，与棒中真实运动的差异可能有物理来源。
* 用 `None` 表示缺失快照，或用 `max_snapshot_gap` 按快照号差设置间断。`h.intervals` 仅比较相邻观测，在间断处保留 `None`。`h.compare(start, stop)` 以端点匹配，中间缺席过的恒星也可能在内。用 `step.shared_ids[step.continuous]` 选择持续出现的恒星。跨越时间轴间断需显式给出 `allow_gaps=True`，此时没有连续观测的粒子。不给缺失恒星推断轨迹或去向。

## 分开控制势和参考轴

每次观测都跟随所采用的中心和静止速度。每个已测的 `h.epochs[k]` 都有三种参考选择，每次只改动一项约定。

| 视图 | 有向参考轴 | 引力势 |
| --- | --- | --- |
| `fixed` | 固定 | 固定 |
| `tilted` | 当地 | 将固定势的轴转到当地参考轴 |
| `epoch` | 当地 | 当地 |

`step.delta(name)` 默认选 `fixed`，用后期减去早期。在共同有效样本上，每项测量满足

$$
\Delta q_{\rm epoch}=\Delta q_{\rm fixed}
 +\underbrace{(\Delta q_{\rm tilted}-\Delta q_{\rm fixed})}_{\rm axis\ effect}
 +\underbrace{(\Delta q_{\rm epoch}-\Delta q_{\rm tilted})}_{\rm potential\ effect}.
$$

替换顺序会影响两项差值。参考轴未知、反向或端点夹角超过 `max_axis_tilt`（默认 30 度）时，只保留固定参考的比较。即使端点对齐，也应检查中间时刻的朝向。将 $R$ 的变化拆成 $R_g$ 的上述三项和同一目标参考下的偏移 $R-R_g$ 的变化。偏移中包含轨道相位和参考半径变化。换势可能使导引半径和偏移沿相反方向变化。

```python
split = step.contributions("radius", reference="epoch")
print(split.terms, split.support.count, split.mean)
np.testing.assert_allclose(split.mean.sum(), split.total_mean, atol=1e-12)
np.testing.assert_allclose(split.second_moment.sum(), split.total_rms**2)
np.testing.assert_allclose(split.covariance.sum(), split.total_std**2)
```

求和时要包括两个非对角三角区在内的**所有**元素。这里对有效恒星求交，使用相同权重。`step.budget()` 按每个坐标自己的有效样本计算矩，`joint` 给出交集计数。默认权重为 `mass_before`，也可选 `mass_after` 或 `count`。有效样本量为 $(\sum w)^2/\sum w^2$。空组或权重总和为零时矩为 NaN。进一步筛选前，请逐一查看各视图的 `action_reason`、`guiding_reason`、`near_transition`、`low_momentum` 和 `near_resonance`。作用量计算失败时，有效角动量仍保留。

### 要求两端都有受力检验依据

使用自适应参考势时，可把原始结果与两端都通过受力检验的子样本对照。以下两颗星在第二次测量时顺序颠倒，位置和速度原点均有改变。两者都能求出导引半径，只有 ID 7 还能通过作用量的轨道活动范围检查。

```python
from examples.adaptive_potential import recipe, sources
from examples.actions_and_migration import observe

field = recipe(particles=False)(sources())
keys = np.array([7, 8])
q = np.array([[2, 0, 0], [9, 0, 1]])
u = np.array([[5, 86, 4], [16, -61, 32]])
early = observe(field, keys, q, u, [1, 0, 0], [0, 1, 0])
late = observe(field, keys[::-1], q[::-1], u[::-1], [2, 0, 0], [0, 2, 0])
pair = p.radial_migration(
    {1: early, 2: late}, times_gyr={1: 4, 2: 4.25}, edges=[0, 4, 12]
).compare(1, 2)
keep = pair.field_support("guiding_radius") & pair.field_support("jr")
screened = pair.matrix(ids=pair.shared_ids[keep])
print(pair.shared_ids[keep], screened.matched.mass_before)
assert screened.matched.count == 1 and pair.matrix().matched.count == 2
```

`field_support(name, reference)` 按 `shared_ids` 顺序返回布尔掩码。两端都须有有限的测量值、通过拟合检验，且覆盖当前点与导引圆（`guiding_radius`、`offset`）或估计的活动范围（`jr`、`jz`）。`axis_effect` 和 `potential_effect` 还要求两种比较同时满足这些条件。如需中途每次观测都可见，再叠加 `continuous`。实际半径与带符号角动量无需引力模型。保留筛选前的计数和两端质量，用来衡量筛选影响。

分别检查 `fixed`、`tilted` 和 `epoch`。各拟合参考视图记录 `source_to_aligned` 旋转矩阵。改变垂直方向时，对齐后的模型不再携带原高度界限，测量视图仍在原坐标系检验。拟合后另做投影只保留原势的判定和当前点覆盖。投影势或未检验的势在这项筛选中全为假。可在拟合时施加[轴对称和赤道反射对称](actions.zh-CN.md)，再用 `symmetrize=False`，直接检验轨道所用的势。解释不同筛选下的变化时，核对前后样本是否仍为同一批恒星。

## 核算样本选择、质量和出生半径

`step.matrix("guiding_radius")` 和 `step.matrix("radius")` 的行是早期分箱，列是晚期分箱。分箱含左边界，最后一箱还含右边界。每张表都保留 `count`、`mass_before` 和 `mass_after`。`probability()` 只在**已匹配、有效且位于范围内**的目标上归一化。空行保留 NaN。范围内的总和加上 `outside` 与 `invalid` 应还原 `matched`。未匹配的 ID 另行核算。

比较长时段时，用 `span = h.compare(start, stop)` 和 `span.matrix()` 直接匹配首尾。若要求每个已记录时刻都观测到该恒星，使用 `span.matrix(ids=span.shared_ids[span.continuous])`。中间时刻的数值有效性和半径范围仍需另查。采样稀疏时，恒星可能在两次观测之间离开孔径又返回。

演化模型可以规定环间交换的概率（[Chen 等 2023](https://doi.org/10.1093/mnras/stad1568)）。若用实测的相邻条件概率表连乘来预测长时段的迁移，就假设当前分箱已经包含预测下一步所需的全部历史信息。例如四颗等质量恒星起初每箱两颗，中间时刻两箱各有一颗去了另一箱，末态四颗都回到原箱。两张相邻概率表的每个去向各占 50%，连乘仍为 50%。按 ID 直接匹配得到的对角线概率却是 100%。两种算法给出的末态分箱总质量完全相同。

要比较 3 kpc 内外的质量变化，把分界放在箱边，分箱范围须覆盖两端。两个方向都采用初始质量。这里小于 3 kpc 的半径对应索引为 0 的行或列。

```python
cut = step.matrix("guiding_radius", edges=[0, 3, 15])
assert cut.invalid.count == cut.outside.count == 0
m0, m1 = cut.mass_before, cut.mass_after
net_out = m0[0, 1] - m0[1, 0]
mass_change_inside = (m1[:, 0] - m0[:, 0]).sum()
np.testing.assert_allclose(
    m1[:, 0].sum() - m0[0, :].sum(), mass_change_inside - net_out,
)
print(cut.count[0, 1], cut.count[1, 0], net_out)
```

在这个受控例子中，按导引半径有一颗恒星移到外侧，没有恒星移到内侧。按初始质量计算，净向外转移了 10 万太阳质量。内侧匹配恒星的总质量减少了 17 万太阳质量，其中另有 7 万来自末期内侧目标自身的质量损失。要得到内侧总质量变化，还须加上末期内侧的新生和进入质量，再减去初期内侧而后来缺失的质量。换用 `"radius"` 或 `reference="epoch"` 复算。两端分居两侧的恒星可能多次穿过分界。向内与向外的转移可以几乎抵消，应同时报告两者。

`step.exchange()` 将匹配恒星的总角动量变化分为 $m_0(\ell_1-\ell_0)+(m_1-m_0)\ell_1$，其中 $\ell$ 是单位质量的 $L_z$。再加上新进入和新生恒星在末期的角动量，减去缺失恒星在初期的角动量。`loss` 已包含该负号。应以两端角动量绝对值的总量为尺度检查 `residual`。没有形成日期时，所有新出现的恒星均计入新进入。缺席可能源于筛选或数据缺失，无法据此判定恒星消失。

矩阵非对角线上的占比依赖箱边位置。[Olsen 等（2026，预印本）](https://arxiv.org/abs/2611.33326)研究了分箱对重建恒星形成史的影响。可对迁移矩阵做一项独立检验。固定成员和权重，在覆盖全部样本的固定内外边界之间，将等间距的内部箱边平移一个箱宽 $w$。若首末半径相距 $d$，则两者分属不同箱的平移比例为 $\min(d/w,1)$。短于箱宽的区间覆盖长度为 $d$ 的平移范围，长度至少为 $w$ 的区间总能跨过一条箱边。

```python
width = 2.0
d = np.abs(np.asarray(step.delta("guiding_radius").in_units("kpc")))
m = np.asarray(step.mass_before.in_units("Msol"))
use = np.isfinite(d) & (m > 0)
predicted = np.average(np.minimum(d[use] / width, 1.0), weights=m[use])
shifts = width * (np.arange(32) + 0.5) / 32
fractions = []
for start in shifts:
    edges = np.r_[0, np.arange(start, 15, width), 15]
    cells = step.matrix("guiding_radius", edges=edges)
    assert cells.outside.count == 0
    mass = np.asarray(cells.mass_before)
    fractions.append(1 - np.trace(mass) / mass.sum())
assert abs(np.mean(fractions) - predicted) <= 1 / len(shifts) + 1e-12
print(min(fractions), predicted, max(fractions))
```

应取总权重为正的共同有效样本。每一对半径在模 $w$ 的平移范围内只贡献一段区间，取 $N$ 个等间距平移量时，平均比例的误差至多为 $1/N$。自适应箱宽不满足这个恒等式。宜同时报告位移分布和跨箱比例。

```python
age = h.cohorts("age", [0, 1, 2, 4], at=11)
for ids in age.groups:
    print(step.matrix(ids=ids).matched, step.budget(ids=ids).jr.rms)
print(step.exchange().residual)
```

跟踪星族前先在一个时刻固定成员（默认最后一次测量）。`age` 以 Gyr 表示。若形成字段为尺度因子，应先用所选宇宙学换算年龄，再通过 `ids=` 和 `values=` 传入。`metallicity`、`custom` 和 `birth_radius` 也需要这两个参数。前两者为无量纲值，应另行记录所用质量分数、对数丰度或类别约定。整数 ID 列表可以直接传给 `matrix`、`budget`、`contributions` 或 `exchange`。按最后时刻选成员会漏掉早期损失。建议分别在两端选择样本做比较，并记录分组结果的 `missing_ids` 与 `outside_ids`。

若有共同坐标系下的**绝对**出生位置记录，请按目录的 ID 逐行提供。形成日期为时间时用物理 kpc，为尺度因子时用共动 kpc，先去除约化哈勃参数。返回的半径均为物理量。下面的函数使用记录了形成尺度因子的历史。

```python
def by_birth(h, ids, xyz, formed_gyr, box_kpc):
    b = h.birth_radii(
        ids, xyz, space="comoving", interpolation="hermite",
        times_gyr=formed_gyr, box_size=box_kpc, max_interval=0.5,
    )
    groups = h.cohorts("birth_radius", [0, 2, 4, 6, 10, 20],
                       ids=b.ids, values=b.radius)
    return b, groups
```

在包围形成时刻的两次观测间插值中心，并归一化线性插值后的有向轴。周期坐标下盒长要与出生位置使用同一空间约定。最小镜像假定两次观测间的移动小于半个盒长。恰好半盒长、缺轴、大倾角、间隔过长、时间轴间断和外推都有各自的诊断。默认按已记录的时钟线性插值。使用尺度因子时，传入形成时刻 `times_gyr` 会改用宇宙时间作为插值参数。Hermite 方法需要这些时刻，使用 $d\mathbf x_\mathrm{com}/dt=\mathbf v_\mathrm{pec}/a$。物理时间情形则用 `space="physical"` 和已存时刻。`center_correction` 衡量 Hermite 相对直线的移动量。应留出中间观测独立检查。该移动量与首次观测半径都无法代表单颗恒星的出生半径误差。

## 重放和检验测量

从仓库根目录运行 `uv run --no-sync python benchmarks/compare/actions.py --particles 384 --scan --curves`。[基准脚本](../benchmarks/compare/actions.py)比较解析相位和独立求积，按四类难度积分轨道，并报告失败数、离散度、焦距验证和轨道拟合。一次本地验证中，64 阶求积通过了全部 384 个球对称对照点。最大归一化作用量误差低于 $10^{-13}$，相对频率误差低于 $10^{-10}$，折回后的相位误差低于 $2\times10^{-9}$ 弧度。32 阶通过 338/384。请同时报告误差和分母。

加入 `--curves`，在相同半径范围内比较 128、1024 和 4096 个基础节点，统计两种有效性掩码的变化。脚本在求得的半径处直接调用势与力，报告角动量平方的相对残差、以局域圆速度平方为单位的能量残差，以及用相对步长 $10^{-5}$ 的力场中心差分检查的本轮频率平方相对残差。这些残差检验返回的根是否满足方程，无法发现整段漏采的分支或确定质量模型是否可靠。

使用本地实测数据时，保存带物理时钟的可移植序列。请将文件留在本地。按需附加 `orientations` 和 `scale_factors` 键。

```python
import json
from pathlib import Path
from pynbodyext.calculate import ValueCodec

def save_input(features, times, **extra):
    data = dict(features=features, times_gyr=times, edges=np.arange(0, 22, 2), **extra)
    payload = ValueCodec(portable_only=True).encode(data)
    Path(".cache/measurements.json").write_text(json.dumps(payload), encoding="utf8")
```

使用从快照号到 `StellarFeatures` 的映射，最后一次测量需要已知的有向轴。追加 `--measurements .cache/measurements.json --steps 4096 --dt 0.5 --per-group 10 --scan`。脚本用最后一次测量作参考，独立检查 ID 交集、两端质量、二维直方图和二阶矩，再检验末帧冻结势。分组依次优先选择低角动量、大偏心率、接近公度和剩余轨道。不能用这一分层样本估计总体比例。

使用 `--control 384` 从最后一个相邻时间段随机抽取最多 384 个匹配 ID，种子为 4921。用各自观测到的初始相点，在统一的轴对称参考势中积分相同的时长。此处 `--steps` 覆盖实际时间间隔，`--dt` 仍用于另一个轨道比较实验。解读 $R$ 的变化前，先检查能量漂移以及 $L_z$ 和 $R_g$ 的变化。对照组与观测端点的 RMS 都采用初始质量加权，只计入五项量全部有效的共同样本。即使没有绕对称轴的力矩，近似作用量也可能波动。波动幅度依赖轨道，不能统一减去一个方差项。

用 `--confocal` 选做生成函数实验。此时合成对照还会比较双分量共焦精确算法与通用势场切线算法的耗时。使用相同的位置与速度方向，把速率按当地逃逸速度的 0.001 至 0.99 倍设置。检查两种方法均有三项相位的样本数。分别用单分量和双分量正质量共焦扁平势拟合中面的向内加速度和 0.4 kpc 高度的垂直回复加速度。基准在 0.75 至 15 kpc 之间取 40 个对数均匀的半径，以相同权重拟合力的对数。请检查参数边界和两个残差。即使网格上的力拟合良好，远离网格的相位仍可能不准。两种情况都采用六阶并保留所有失败轨道。用 `--steps 16384 --dt 0.25 --stride 4 --rtol 5e-11 --atol 5e-13` 将时长增至 4096 Myr，保存 4097 个时刻。减小保存步长可检查混叠。每个已存相位点都需要做求积，拟合可能需要数分钟。

两组本地模拟检验中，即使将求积阶数加倍几乎不改变结果，低角动量轨道在不同相位上测得的径向作用量也比普通对照组更分散。在独立留出的 384 颗匹配恒星上，以 0.1 为阈值，只检查转向矩形四角时有 370 条固定势轨道两端通过，检查九个矩形时有 335 条通过。各自样本按初始质量加权的 $\sqrt{(\Delta J_R)^2+(\Delta J_z)^2}$ 均方根由 24.14 降至 15.17 kpc km/s。这一差异来自样本筛选，共同样本的作用量数值未变。

焦距选择应在独立时间段验证，只对覆盖率相同的轨道与自动规则作比较。建议改变势的展开尺度和阶数、采样、拟合参考势、参考轴、孔径、观测间隔和径向范围。比较通过率，并对**相同恒星**比较结果。

区分向内和向外的迁移，改变条件半径（[Bellardini 等，2026](https://arxiv.org/abs/2605.06781)、[Steel 等，2026](https://arxiv.org/abs/2607.00077)，预印本）。作用量变化可能来自加热、坐标定义变化或近似误差。两个端点无法确证扩散、共振捕获或不可逆性。扰动相干性的作用参见 [Hamilton、Modak 与 Winter-Granic（2026），预印本](https://arxiv.org/abs/2612.23376)。
