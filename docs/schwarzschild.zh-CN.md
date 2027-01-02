# 固定势中的 Schwarzschild 轨道叠加

[English](schwarzschild.md) · [可运行示例](../examples/schwarzschild.py) · [性能和对照实验](schwarzschild_performance.zh-CN.md) · [设计决策](adr/0085-orbit-superposition.md)

给定引力势和示踪星族，哪些非负轨道混合能再现数据？先积分一次，用每条轨道在各个格子里的驻留时间构造线性模型的一列。随后可以单独改变投影、示踪量或权重假设。

**解依赖给定的势、采样到的轨道和数据模型。** 即使完全匹配数据，也可能存在不同的轨道分布。要说明引力自洽，还需要检验所有引力源的密度和势是否一致，必要时迭代求解。判断稳定性还需要在足够的粒子数、力分辨率和时间积分精度下做独立的自引力演化实验。

## 第一次拟合

下面用四个视向速度通道区分两条方向相反的轨道。这个一致性检验设定两条轨道分别代表 3 和 1 个太阳质量。单靠测光总量可能无法区分旋转方向。

```python
from pynbodyext import properties as p, viz
from pynbodyext.analysis import schwarzschild as sc

field = p.fit_potential([[1, 0, 0]], [1e10], scale_radius=1, nmax=0, lmax=0)
starts = sc.orbit_starts([[1, 0, 0], [1, 0, 0]], [[0, 90, 0], [0, -90, 0]])
lib = sc.build_library(field, starts, dt=0.25, steps=2048, method="yoshida4")
camera = viz.Camera([0, 0, 0], [0, 0.8, 0.6], 6, 6, 16)
view = lib.project(camera, velocity_edges=[-200, -40, 0, 40, 200])
target = view.predict([3., 1.])
fit = lib.fit(view.constraint("losvd", target), total_mass=4.)
print(fit.weights, fit.chi2, fit.diagnostics["rank"])
grid = viz.orbit_panels(target, view.predict(fit))
```

运行 `uv run --no-sync python examples/schwarzschild.py --output .cache/rings --convergence`，用独立的解析相位生成目标。请选择新目录，查看 `fit.png`、`families.png`、`distribution.png` 和 `sensitivity.png`。可选的收敛实验改变积分时长、时间采样和初始半径数。[报告](schwarzschild_performance.zh-CN.md)给出结果与复现设置。

## 统一坐标和势

按[轨道指南](orbits.zh-CN.md)处理周期边界、定心、扣除整体速度、定向并拟合全部引力源。保存中心、速度零点、坐标变换和选择条件。长度用物理 kpc，时间用 Myr，速度用 km/s，比能用 (km/s)²。建议传入带单位的数组。裸数值按这里指定的单位解释。

- 球对称、轴对称和三轴展开可用 `PotentialExpansion`，有限盘网格可用 `CylindricalExpansion`。积分前可以相加兼容的模型。检查各成分的力、分辨率和覆盖域，尤其是中心和远心点附近。
- 发射和积分使用同一个[固定粒子场](orbits.zh-CN.md)。`particle_field` 与 `direct_field` 根据按输入顺序排列的物理源数组、引力常数和有效求解设置生成标识。库只保存摘要，另行指定的 `field_id` 也参与计算。单位换算后的数值须逐位相同。早先按匿名粒子回调记录的发射条件需重新生成。使用 FMM 时，设 `block_size=1` 可以在示踪粒子分批方式变化时固定各测点的展开中心。
- 自定义函数接收势主轴坐标下形状为 `(n, 3)` 的位置，返回形状为 `(n,)` 的势和 `(n, 3)` 的加速度，单位分别为 (km/s)² 和 (km/s)²/kpc。对 `start_space` 和 `build_library` 使用同一 `field_id`，包含版本与参数。未指定时，签名只能利用函数限定名和测量结果，无法重建回调内部的隐藏状态。
- 整个势共用一个角速度。正 `pattern_speed` 绕 +z 轴旋转，单位为 km/s/kpc。将角速度换算为 Myr 的倒数后，时刻 $t$ 的角度为 $\theta(t)=\theta_0+\Omega_p t$。`phase` 是零时刻相位，单位为弧度。起始时刻 `start` 可以非零。

积分器推进惯性位置 $x$ 和惯性速度 $v$。为了在同一图案朝向下观测，轨道库保存 $q=R_z(-\theta)x$ 与 $u=R_z(-\theta)v$。旋转系位置的导数为 $\dot q=u-\Omega_p\hat z\times q$，计算视向矩时使用的是 $u$。静态势监测能量，旋转势监测 Jacobi 积分

$$
E_J=\Phi(q)+|u|^2/2-\Omega_p L_z
    =\Phi(q)-\Omega_p^2 R^2/2+|\dot q|^2/2 .
$$

其中 $L_z=(q\times u)_z$ 为单位质量角动量的 z 分量，单位是 kpc km/s。在非轴对称势中它可以随时间变化。空间镜像可能要求同时做特定的速度变换。直接反转惯性速度通常会改变 $E_J$。每个请求的初值都独立积分。

## 选择轨道初值

**从模拟采样。** 已定心的恒星可用 `sc.orbit_starts(sim.star, count=1000, seed=7)`。先选取物理恒星并去除风粒子。默认等概率抽取输入行。`replace=True` 允许重复，只有快照无标识时才用 `id_field=None`。也可以传入坐标数组和整数 `ids=`。按输入顺序附加 `tags={"age": age, "metallicity": z}`，年龄用 Gyr，金属丰度用线性值，二者非负。沿每条轨道标签保持不变。这里不从光谱反演星族。

[StellarFeatures 或 StellarComponents](stellar_decomposition.zh-CN.md) 可以提供已选星的位置、速度、ID 和坐标来源。其轴向作为元数据保留，轨道 z 轴仍取势的 z 轴。请共同变换势与恒星。粒子分类和原质量保持原样。即使初值来自一颗模拟恒星，拟合权重描述的也是离散分布函数中一条基轨道代表的质量。

**无须真实六维星表。** 指定势主轴坐标中的位置和能量面。下面借用前面的球对称势演示旋转约定。研究非轴对称星系时，换成自己的棒势展开。

```python
sites = [[1., 0., 0.1], [2., 0., 0.1]]
bar_starts = sc.start_space(field, sites, [-6000., -4000.], lz=[30., 55.],
                            pattern_speed=20., phase=0.3, start=5.,
                            dither=4, jitter=0.01, seed=7)
bar_library = sc.build_library(field, bar_starts, dt=0.125, steps=2048,
                               method="yoshida4", classify=True)
print(bar_library.invariant, bar_library.status_counts)
```

采样器在能量面或 Jacobi 面上求出允许的速率。`lz` 表示初始惯性系 $L_z$。`angle` 可指定子午面速度从径向向外转向 +z 的角度，省略时随机均匀取角度。没有 `lz` 时，默认在旋转系速度空间各向同性抽取方向，也可以给出 `direction`。各坐标逐行广播，网格的笛卡尔积需要显式构造。不可达位置会报错。

`dither` 将邻近初值分组。`jitter` 以 kpc 为单位扰动三个位置分量，随后重新求速度。位置和方向均指定且扰动为零时可能得到重复初值。仅当展开系数可验证轴对称时，才允许 `azimuths>1`。`parent` 记录原始输入行，`duplicate_of` 指向第一条完全相同的相点。`duplicates="error"` 可拒绝重复。拟合时用 `groups="parent"` 让组内成员等质量，任何成员被排除会使整组失效。单独给每个副本自由权重会改变某些正则化的偏好。

## 测量并检查轨道库

`build_library` 接受原有的积分选项，包括负步长、输出间隔 `stride`、蛙跳法、四阶 Yoshida 和自适应 DOP853。也可直接压缩已有的 `OrbitTrack`。如需保留粒子 ID 和标签，可传入与轨迹初值逐行一致的 `OrbitStarts`。在计算图中可以共用轨迹。

轨道库用 `requested_backend` 记录本次请求，用 `backend` 记录积分实际使用的求值器。混合势逐分量的选择见 `component_backends`。预先编译的 NumPy 场只接受 `auto` 或 `numpy`，冲突请求会在积分前报错。回调标为 `external`。传入已有轨迹时保留原求值器记录，缺少证据时标为 `track`。缓存命中时看到的是原始计算的记录。

DOP853 在一批轨道内联合控制误差。轨道库用 `adaptive_batch_stops` 保存隔离失败轨道后的各组右端下标，右端不含在组内。数值回放应保持分组，独立工作线程可以并发处理这些组。

```python
from pynbodyext.calculate import Pipeline

expansion = p.PotentialExpansion(1., nmax=0, lmax=0)
track = p.OrbitIntegration([1, 0, 0], [0, 90, 0], dt=0.25, steps=2048, source=expansion)
graph = Pipeline({
    "field": expansion, "track": track,
    "frequencies": p.OrbitFrequencies(n_terms=2, classify=True, source=track),
    "library": p.OrbitOccupations(max_samples=512, source=track),
})
products = graph(sim)
```

这里的 `sim` 是已定心、总质量非零的快照。对 `products["library"]` 可以继续投影和拟合。独立的 `OrbitFrequencies` 结果保留详细频率证据。如希望轨道库也保留简要分类信息，给归约步骤传入 `classify=True`。直接分批建库则无须在图中缓存全部轨迹。

- 先看 `integration`、`time`、`duration`、`accepted_steps`、`min_step`、`max_step` 和 `force_evaluations`。自适应求解器按批次控制误差，一批内的轨道共享内部步数。计算驻留时间使用实际输出时钟。
- `energy` 和 `jacobi` 是初值。除了 `max_relative_error`，也要看 `max_absolute_error`。接近零的守恒量或势零点的改变会影响相对误差。默认排除相对漂移无定义或超过 $10^{-3}$ 的轨道。`max_drift=None` 取消拟合的这一筛选，轨道族分析仍检查守恒。
- `cycles` 通过穿越各坐标极差中点的次数估计振荡周期数，每次穿越计半个周期。`effective_cycles` 取三轴最大值，快轴可能掩盖慢轴。`min_cycles` 可排除时间覆盖不足的轨道。`escape_radius` 标记任一输出时刻半径超过指定 kpc 阈值的轨道，单靠越界不能断言轨道逃到无穷远。
- 检查 `status_counts`、`reason`、`valid` 和最小、平均、最大半径。函数定义域越界、非有限轨迹或自适应失败可以单列标记，并拆分批次重试其他轨道。未识别的场错误继续上报。失效列保留序号且权重必须为零。
- `classify=True` 且至少有 32 个采样点时，复用原有频率图，每个窗口寻找两条谱线。检查 `omega`、`diffusion_by_axis`、`possible_line_switch`、`circulation` 和 `circulation_axis`。`tube`、`box` 和 `x1-related` 都是候选分类。`unclassified` 仍计入总量。积分太短、证据模糊或关闭分类时，全部轨道都可能未分类。

梯形积分按实际时间间隔分配节点权重，两端各取相邻间隔的一半，再除以总时长。超过 256 个节点时，默认按驻留概率划分等概率区间，每条轨道在各段随机保留一个节点，赋等权。`seed` 控制抽样。设 `max_samples=None` 可保留全部输出节点。诊断始终使用完整输出时钟。应分别检验减小步长、增加输出频率、延长积分、增加保留节点、更换随机种子及初始采样的影响。

## 构造观测量和约束

贡献矩阵按 C 顺序展平数据行，一个初值对应一列，系数乘以 `Msol` 为单位的质量。`matrix("F")` 返回 CSC 稀疏矩阵。光度约束要提供正的 `mass_to_light` 标量或向量，单位为每单位光度对应的太阳质量。默认光度单位 `"1"` 表示自行声明的相对尺度，例如某波段的太阳光度。用瓦特表示功率时设 `light_unit="W"`。切勿混合不一致的测光零点。可在同一组质量未知数上，给不同约束指定不同波段或质光比。

```python
import numpy as np
from pynbodyext.calculate import Bin1D

edges = np.linspace(-3, 3, 9)
grid3d = Bin1D("x", edges=edges) @ Bin1D("y", edges=edges) @ Bin1D("z", edges=edges)
cells = lib.intrinsic(grid3d)
reference = cells.predict([3., 1.])
light = lib.project(camera, mass_to_light=[2., 4.], psf=[[1, 2, 1]])
observed = light.predict([3., 1.])
data = [
    cells.constraint("density", reference, error=0.1),
    light.constraint("F", observed, error=0.01),
    light.constraint("Fv", observed, error=1.),
    light.constraint("Fv2", observed, error=100.),
]
joint = lib.fit(*data, total_mass=4.)
assert np.isclose(light.predict(joint).budget["total"], 1.75)
```

这里用合成的原始累积量作第二个检验。独立目标可用 `cells.observe(sim.star)` 或 `view.observe(position, velocity, weight)`。光度约束的输入是线性光度。固定质光比时可自动转换快照质量。不同轨道的质光比不同时，需要独立提供光度。坐标应已在势主轴系中，若为惯性坐标则指定 `epoch`。约定匹配时也可直接传入已有的目标数组。

| 约束来源 | 信号 | 几何约定 |
| --- | --- | --- |
| `lib.intrinsic(grid)` | `F`、`density`、`Fvx`、`Fvx2`、`Fvxvy` 等笛卡尔分量 | 使用没有筛选或变换的固定 x、y、z 分箱，或以 kpc 为单位的三组边界。数组按 x、y、z 排列。 |
| `lib.project(camera)` | `F`、`brightness`、`Fv`、`Fv2`，可选 `losvd` | 势主轴系中的正交相机。图像按 y、x 排列，速度通道为末维。沿相机法向为正，扣除 `systemic_velocity`。 |
| 两者均可 | 给出标签时可用 `Fage`、`Fmetallicity` | 对示踪量累加，预测时除以 `F` 得到物理均值。 |

`F` 是格子内的质量或光度积分量。`density` 和 `brightness` 分别除以格子体积或探测器像素面积。`moments=False` 可跳过速度矩。速度通道取区间内积分权重，包含最后一个右边界。相机包含下边界、排除上边界。指定 PSF 时，使用[投影运动学](../pynbodyext/kernels/kinematics.py)的同一套卷积偏移，对每张原始累积图和每个 LOSVD 通道分别处理。图像核的两维均需为奇数，元素非负且有限。先给相机预留边缘区域以接收周围的光，再选择拟合孔径。

**截断后不重新归一化。** 在舍入误差内，有效列满足 `inside + outside = 1` 和 `coverage + psf_loss = inside`。应用质光比之前，速度直方图的积分为 `coverage - velocity_loss`。完全不可见的轨道仍可在总质量约束下具有权重。`prediction.budget` 使用输出的质量或光度单位。`view.family_budget(fit, mask=...)` 给出所选格子内实际接收到的各轨道族份额。可与整个质量解的 `fit.family_fractions` 对比。

## 处理误差和非线性

对于格子权重 $F$、均值 $V$ 和中心速度弥散 $\sigma$，拟合线性行 $F$、$FV$、$F(V^2+\sigma^2)$ 或完整 LOSVD。叠加后再求 $V$、$\sigma$、$V/\sigma$ 和均方根速度。`prediction.kinematics([1., 2.])` 调用已有的孔径统计。空格子的强度比值无定义。原始二阶矩与均值平方接近时检查 `dispersion_resolved`。方差的绝对值若不超过原始二阶矩尺度的 64 倍机器精度，数值宽度记为零并标记为未分辨。像素或孔径的随机运动能量低于该相对分辨率时，不给出速度与弥散之比。对整体速度偏移很大的冷流，应在累积之前扣除合适的系统速度。

- `block.constraint(field, target, error=..., mask=...)` 接受标准差标量、误差图或每个选中行对应的误差。布尔值 True 选中格子。`covariance=` 接受按选中行排序的对称正定矩阵，单位取行单位的平方。不同约束块间有相关性时需联合构造一个 `OrbitConstraint`。
- 对**真实速度矩**的估计，可用 `view.kinematic_constraint(F, V, sigma, C, mask=keep, convention="moments")`。要求通量和弥散为正。完整协方差按字段分块，依次是全部选中 $F$、所有 $V$ 和所有 $\sigma$，数值单位为指定通量单位和 km/s。`raw_moments` 用 $J C J^T$ 做一阶传播，每个格子的导数为

$$
J_i=\begin{pmatrix}
1&0&0\\
V&F&0\\
V^2+\sigma^2&2FV&2F\sigma
\end{pmatrix}.
$$

低信号或接近零弥散时，一阶近似可能不可靠。高斯拟合的参数或归一化 Gauss–Hermite 系数通常无法直接作为原始矩使用。必要时应单独标定线性响应。来自同一批带噪光子的通量、通道积分和矩不能当成独立数据重复计算。

## 求权重并检查可识别性

目标函数为 $\|L^{-1}(Aw-b)\|^2+\lambda\|P(w-p)\|^2$，满足 $w\ge0$、$Ew=d$ 和 $LL^T=C$。软约束默认误差为每行数值单位下的 1。缺少可靠的误差模型时，`chi2` 只能作为偏差度量。`fit.penalty` 和 `fit.objective` 分别报告已乘系数的正则项和总目标值。使用投影梯度法或 SLSQP 时，请查看 `fit.solver_check` 的[停止检查](schwarzschild_performance.zh-CN.md#单独检验优化是否停止得太早)，特别是在各项误差尺度差别很大时。

| 选项 | 约定 |
| --- | --- |
| 硬约束 | 单个块用 `hard=True`，全部轨道用 `total_mass=`，对应示踪量的总和用 `block.total(value)`。`block.total(value, error=s)` 则为软约束。硬约束不附带统计误差。 |
| 求解器 | `auto` 对小型显式软约束使用稠密 NNLS。更大的系统或单个系数全正的总量约束用稀疏投影迭代。一般硬等式先求可行点，再用 SLSQP。不相容的非负系统抛出 `InfeasibleConstraints`，数值求解失败另行报告。软约束的大残差会保留。 |
| 自定义行与求解器 | `sc.OrbitConstraint(A, b, name="...", unit="...")` 接受稠密、稀疏矩阵或线性算子。自定义列应携带 `library_signature`、`valid`，算子还需 `source_signature`。传入求解函数和带版本的 `solver_id`。函数接收 `WeightProblem`，返回每组独立轨道束的质量。框架复查非负性与硬等式。 |
| 正则化 | `regularization=` 设置 $\lambda$，默认 $P$ 为单位矩阵且 $p=0$。`prior=` 以太阳质量为单位。`penalty=sc.smoothness(pairs, n)` 构造显式邻接差分，也可自定义矩阵。正则作用于原始轨道质量列，强度要配合单位、误差及采样密度。 |

用一个只有一行观测的例子，可以看清正则化可能掩盖的精确自由度。

```python
c = sc.OrbitConstraint([[1, 0, 0]], [1.], name="inner")
first = sc.fit_weights(c, total_mass=4.)
alt = sc.fit_weights(c, total_mass=4., regularization=0.5, prior=[1., 3., 0.])
span = sc.fraction_bounds([False, True, False], c, total_mass=4.)
print(first.diagnostics["nullity"], span.lower, span.upper)
```

内侧轨道的质量固定为 1，另两条轨道共享质量 3。零空间维数为一，第二条轨道可占总量的 0 到 75%。先验偏好其中一个端点。`fraction_bounds` 分别求解两个线性规划，并返回实现上下界的权重。可以指定候选轨道族名称及 `library=lib`，或按原始列顺序传入布尔掩码。`tolerance` 限制经 Cholesky 白化后每个软残差分量的绝对值。该盒约束与行顺序有关，不自动对应置信水平，也不包含正则代价。

先查 `fit.residuals` 和 `fit.residual_map(name)`，再读 `fit.diagnostics`。按行归一化的 SVD 包含硬等式，排除正则项。零空间向量以及几乎平行或反平行的列，都对应施加非负性之前的独立轨道束。`uncovered` 与 `weak` 只看软数据。大矩阵或流式算子只给出维数界，详见[性能指南](schwarzschild_performance.zh-CN.md)。正权重、有效轨道数和残差本身均无法证明唯一性。

用 `fit.score(*held_out)` 检验独立的软数据。不同拟合共用相同轨道列时，`sc.compare_fits(*fits, validation=[held_out_block])` 可保存这些分数。更换轨道库后要分别重测验证矩阵并评分。只有数据、掩码和误差相同的代价才可直接比较。对于不同的轨道库，`compare_fits` 不给出按列序号相减的质量距离。`view.compare(other, field="losvd")` 会检查是否具有相同初值和几何，返回计入截断损失的逐轨道总变差距离。新的初始网格应通过同一探测器上的预测比较。

## 重用和解释

- `fit.distribution(radius_edges, circularity_edges)` 保留范围外及未能计算坐标的质量。默认的有界代理量是 $\langle L_z\rangle/(\sqrt{\langle r^2\rangle}\sqrt{\langle v^2\rangle})$，使用沿势主轴分解的惯性速度。只有直接提供静态 `PotentialModel`，且方位平均势能给出唯一稳定圆轨道参考时，`coordinate="epsilon"` 才能取 $\langle L_z\rangle/J_c(E)$。在三轴势中这只是比较基准，不增加运动积分。仅有轨迹或使用旋转势时不提供该参考。
- `lib.replay(fit)` 将正质量按保存的驻留节点展开。`inertial=True` 会恢复逐时刻的原始朝向，直接合成一幅图会抹平旋转图案。`lib.resample(fit, n, seed=7).snapshot()` 根据拟合质量和驻留时间抽取等质量合成恒星。源 ID 仅保留出处，新恒星没有被赋予永久 ID。
- 可用 `viz.orbit_panels`、`viz.orbit_family_panels`、`viz.orbit_distribution` 和 `viz.orbit_sensitivity` 绘图。`model.difference(target)` 保存带符号残差图。`model.observation()` 接入已有图像和面板接口。`kinematic_mask` 只影响显示。
- 初值、库、贡献矩阵、地图、拟合、比较、重采样和显式约束均可用 `.save(new_path)` 和 `type(product).load(path)` 读写。轨道库与贡献矩阵可通过 `path=` 直接写盘，用 `lazy=True` 重开。流式约束应根据原始贡献文件和目标重建。将独立测量结果视为只读，并一同保存势参数、先验、掩码和自定义代码。各层签名分别包含实际样本、单位、控制参数、列顺序、响应、数据和求解设置。不要单独以文件路径作为缓存键。

## 方法依据

[Schwarzschild (1979)](https://doi.org/10.1086/157282) 奠定了驻留时间加权的轨道基方法。[Vasiliev 与 Athanassoula (2015)](https://arxiv.org/abs/1505.03148) 将图案旋转、轨道采样与自引力稳定性检验联系起来。[Vasiliev 与 Valluri 的综述](https://arxiv.org/abs/1909.03119)及其[实现研究](https://arxiv.org/abs/1912.04288)启发了轨道生成、探测器响应和约束优化的分层。这里每组实验固定势、观测几何和图案速度。

[Thater 等 (2022)](https://arxiv.org/abs/2205.04165) 指出利用对称性时要核查速度变换。[Tikhonenko 等 (2026)](https://arxiv.org/abs/2607.29406) 研究接近正视的棒星系，提示要检验速度零点、Jacobi 积分和不同投影。在一个模拟棒星系中的恢复精度无法直接标定任意势的参数搜索。

[Zhu 等 (2018)](https://arxiv.org/abs/1711.06728) 与 [Rutherford 等 (2026)](https://arxiv.org/abs/2608.14012) 的工作提示同时保存半径、圆度、星族信息与明确的孔径收支。比较数字前应统一定义和权重。[Reiter 等 (2025)](https://ucrisportal.univie.ac.at/en/publications/quantifying-biases-in-orbit-superposition-modelling-with-non-para/) 展示了反向旋转体系为何值得检查完整速度分布。

[Neureiter 等 (2021)](https://arxiv.org/abs/2009.08979) 与 [Lipka 和 Thomas (2021)](https://arxiv.org/abs/2104.10168) 讨论熵、先验选择和模型自由度。熵依赖参考测度。这里用显式二次正则保留稀疏线性运算，改变强度并检验留出数据。[Zhang 等 (2026)](https://arxiv.org/abs/2607.00117) 研究加速势参数搜索，[Khoperskov 等 (2026)](https://arxiv.org/abs/2612.26830) 直接拟合光谱。这两个方向可以在固定势和原始观测量模型之外另行扩展。
