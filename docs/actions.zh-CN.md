# 作用量、角变量与导引中心

[English](actions.md) · [势模型与轨道积分](orbits.zh-CN.md) · [恒星径向迁移](migration.zh-CN.md) · [可运行示例](../examples/actions_and_migration.py)

## 从一条轨道开始

```python
import numpy as np
from pynbodyext import properties as p

model = p.isochrone_potential(1e11, 3, vertical_scale=1)
x, v = [5, 0, 1], [30, -115, 40]
a = p.orbital_actions(model, x, v)
g = p.guiding_centre(model, x, v)
assert a.valid[0] and g.valid[0] and a.jphi[0] < 0
print(a.actions, a.angles, a.frequencies)
print(g.guiding_radius, g.epsilon, g.epsilon_local)
```

位置、速度与势必须位于同一个已定中心的惯性参考系。裸数采用物理 kpc 与 km/s。第二个参数也可以是含单位的快照，同时提供位置和速度。若第一个参数是 `StellarFeatures`，则相空间坐标、势、参考轴和整数 ID 均已给出。结果沿用原行序。即使只有一个粒子，正则量也按径向、方位、垂直排列为三列。比作用量的单位是 kpc km/s，角变量为对 $2\pi$ 取模的弧度，角频率为 km/s/kpc。用角频率推进相位时要先统一时间单位。

对于带恒星 ID 的快照，可共用一次运动学测量。自动拟合使用所提供的质量分布。先确定物理中心、静止速度、测量自旋的孔径与风粒子的筛选条件。如果输入只是示踪粒子样本，应另行提供质量模型。

```python
from pynbodyext.calculate import Pipeline

k = p.StellarKinematics()
plan = Pipeline({
    "targets": k,
    "actions": p.OrbitalActions(source=k, symmetrize=True),
    "circles": p.GuidingCentre(source=k, allow_average=True),
})
# out = plan(sim)
```

这里两项显式设置有不同的物理含义。`symmetrize=True` 在计算能量和作用量前投影整个势。`allow_average=True` 保留示踪粒子的实际能量，并对参考圆环取平均。如需使用相同的参考能量，先构造 `model.axisymmetric(pole)`，再把同一批对齐的相空间坐标传给两个函数。多极展开沿任意指定的有向轴保留偶数阶带谐项。柱坐标网格需要关于中面镜像的高度节点及已对齐的轴，扁平解析势也要求轴对齐。投影消除了绕该轴的力矩。做力矩和轨道研究时请保留原始模型。

若 `field = p.PotentialExpansion(2, nmax=6, lmax=0)`，可以使用 `p.OrbitalActions(x, v, source=field)` 与 `p.GuidingCentre(x, v, source=field)`。后者也接受 `RotationCurve`。`p.FitOrbitActions(source=integration)` 可复用已保存的 `OrbitIntegration`。重放可移植记录时，配方设置、独立结果类型和数组单位均可恢复。

## 选择方法

| 选项 | 适用的参考势 | 主要计算量与限制 |
| --- | --- | --- |
| `auto` | 依次判断球对称等时势、其他球对称势、扁平轴对称势 | 按下述方法自动选择。拟合得到的扁平势通常需要近似。 |
| `isochrone` | 球对称、共用同一等时势尺度，零尺度给出点质量 | 解析求解，无需求根。排除撞向点质量奇点的轨道。 |
| `spherical` | 覆盖整个轨道的静态球对称势 | 确定径向转向点，对径向动量及其导数积分。独立于解析近点角。 |
| `staeckel` | 精确共焦的扁平分量或平滑、中面对称的轴对称势 | 两次求积。一般势中的焦距与可分离性误差常占主导。 |
| `cylindrical` | 满足 $\Phi_R(R)+\Phi_z(z)$ 的势，通常由用户提供力场函数 | 两个独立振荡。混合势差指标超过 $10^{-7}$ 时拒绝该行。 |
| `adiabatic` | 垂直运动快、耦合弱的薄盘轨道 | 先在固定 $R$ 上求垂直作用量，再在中面用 $\lvert L_z\rvert+\gamma J_z$ 求径向作用量。只返回作用量，保留真实有符号的 $J_\phi$。应检查 `gamma` 敏感性。 |
| `fit_orbit_actions` | 静态势中时长与采样密度充分的规则管轨道 | 积分后分别拟合作用量和相位。要求相位覆盖充分、参考轨道合适且残差小。 |

外部函数应在对齐后的坐标系中遵守[轨道积分](orbits.zh-CN.md)的向量化势和加速度约定。需显式声明对称性。使用者须保证整个轨道上的对称性与光滑性，少量探测点只能排除部分不相容的输入。外部势零点可任意选取。对有限质量模型，$E\ge0$ 表示非束缚。两条路径都不外推实测网格，也不在作用量空间追踪旋转扰动。

对显式指定的可加外部势（`method="cylindrical"`），若观测点在轴外、$L_z=0$ 且 $v_R^2+2[\Phi(R,0)-\Phi(0,0)]$ 为可分辨的正值，则在零半径处折回。分别保留有效的径向与垂直相位，屏蔽方位角变量和频率。中心不可达、处于中心分界或初始位置恰在轴上时不使用此解。数值分辨不足的非零角动量不会被舍入到这一分支。

球对称定义为 $J_\phi=L_z$、$J_z=L-|L_z|$，以及

$$
J_R=\frac1\pi\int_{r_p}^{r_a}\sqrt{2[E-\Phi(r)]-L^2/r^2}\,dr.
$$

在 [Hénon（1959）](https://ui.adsabs.harvard.edu/abs/1959AnAp...22..126H/abstract) 的等时势中令 $\mu=GM$、尺度为 $b$，则 $J_R=\mu/\sqrt{-2E}-(L+\sqrt{L^2+4\mu b})/2$。实现对近心根和冷轨道作用量的表达式做了有理化处理。将两个振荡相位的共同零点设在近心点与升交点重合的位置。耦合系统中，其他向上穿过赤道面的时刻，正则垂直角可能不为零。平面和圆轨道的相应振荡相位无定义。极轨道没有有向的方位导数。有限势核中的纯径向轨道保留径向相位。请使用逐分量有效掩码。

对 [Kuzmin 与 Kutuzov（1962）](https://eprints.iliauni.edu.ge/8712/)的模型，令 $a\ge b>0$，$\Delta^2=a^2-b^2$。取 $x=\Delta\sinh u$、$R=x\cos w$、$z=\sqrt{x^2+\Delta^2}\sin w$，则 $(x^2+\Delta^2\cos^2 w)\Phi$ 可分为单变量函数之和。共焦分量相加仍有此性质。在转向点间分别积分 $p_u\,du$ 和 $p_w\,dw$，对两项作用量关于能量和分离常数的雅可比矩阵求逆，得到哈密顿–雅可比积分的导数。此时 `radial_bounds` 和 `eccentricity` 使用 $x$，不能当作柱半径的实测极值和偏心率。`vertical_limit` 在此代表纬度，在柱坐标可分离问题中代表高度。

$L_z$ 非零时改用 $y=\operatorname{asinh}(\tan w)$，积分时取 $dw=\operatorname{sech}y\,dy$。这能分辨靠近极点的离心势垒，避免纬度被舍入到 $\pi/2$。$L_z$ 恰为零时保留纬度并在穿轴点折回。固定其他初始坐标，避开过渡区，从两侧趋近零角动量时，箱轨道满足 $\Omega_\phi\to\operatorname{sgn}(L_z)\Omega_R/2$，径向作用量的一阶减少量为 $|L_z|/2$。环轨道满足 $\Omega_\phi\to\operatorname{sgn}(L_z)\Omega_z$，垂直作用量的一阶减少量为 $|L_z|$。

### 改变求积节点时保持势场不变

同一位置的势不能随同批查询的其他点改变。快速多极法可为多个目标点共用一个局部展开（[Dehnen 2014](https://arxiv.org/abs/1405.2255)）。增加一颗恒星或加倍求积阶数可能使展开中心移动，进而改变原位置的势。仅收紧受力误差上限无法保证势值相同。

使用已构建的[粒子势场](../pynbodyext/gravity/README.zh-CN.md)时，可设 `block_size=1` 让每个目标点独立求值，或用 `theta=0` 打开各级节点。两种方式都可能增加耗时。作用量求积会拒绝声明 `batch_dependent=True` 的函数。下例需要原生扩展，用一个点质量核对独立球对称求积和开普勒解析解。

```python
import numpy as np
from pynbodyext import properties as p

field = p.particle_field(
    [[0, 0, 0]], [1e11], method="fmm", block_size=1, threads=1,
)
x, v = [5, 0, 1.1], [18, 135, 18]
numerical = p.orbital_actions(field, x, v, method="spherical")
exact = p.orbital_actions(p.isochrone_potential(1e11, 0), x, v)
assert numerical.valid[0]
np.testing.assert_allclose(numerical.actions, exact.actions, rtol=1e-8)
```

仍需检验整个轨道范围的对称性与光滑性。普通粒子快照和周期镜像都可能破坏这些条件。研究盘时可拟合对称参考势，若只需要导引半径，也可用中面 `RotationCurve`。单条旋转曲线不能提供三维轨道能量。

### 独立检查精确扁平势

对每个分量取 $U^2=x^2+a^2$、$V^2=b^2+\Delta^2\sin^2w$。各分量的度量因子 $U^2-V^2=W$ 相同，且 $W\Phi=-\sum GM(U-V)$。精确算法用这些单变量函数的差商求解。接近焦轴时，径向与纬向截面使用同一个分离常数，符号相反。若各项几乎完全相消且离心势垒很弱，只将这个常数用给定相点和 50 位十进制精度重算。这样能减少运算中的消减误差，无法恢复实测位置、速度或参考轴已丢失的精度。

单分量势还允许另一种校验。对向上穿过赤道面的相点，令 $I=[(R^2+\Delta^2)v_z^2+L_z^2]/2-\Delta^2 E+GM b$，构造

$$
F(q)=2[E(q^2-a^2)+GM\,q-I]\,(q^2-a^2)-\Delta^2L_z^2.
$$

当四个实根互异时，对 $q\sqrt{F(q)}/(\lvert q^2-a^2\rvert\sqrt{q^2-b^2})$ 积分。在大于 $a$ 的两个根之间得到 $\pi J_R$，从 $b$ 积到 $(b,a)$ 中的根得到 $\pi J_z/2$。对 $(E,I,L_z)$ 求导后将作用量的雅可比矩阵求逆即可得到频率。[回归测试](../tests/test_action_angles.py)保留了靠近分界的输入和按此方法计算的参考值。$L_z$ 非零但很小时，建议加做 128 阶比较。用已对齐势的编译函数、显式方法和焦距可单独测试通用势场算法，它仍按近似方法诊断。

### 估计分离误差

对一般势，依照 [Binney（2012）](https://doi.org/10.1111/j.1365-2966.2012.21757.x)在观测点固定两条坐标切线。根据局部力的梯度估计 $\Delta^2$，探测位置离中面至少 $0.02R$。排除非正、分辨不足或两种求导顺序不一致的估计。`focal_length` 可指定固定正焦距，单位为 kpc。

以下用下标表示势的偏导。长球坐标可分离条件给出

$$
\Delta^2=z^2-R^2+\frac{3(z\Phi_R-R\Phi_z)+Rz(\Phi_{RR}-\Phi_{zz})}{\Phi_{Rz}}.
$$

若势在该坐标系下可分离，右端在有定义之处应为常数。关于可分离性与坐标选择的关系，见 [An（2013）](https://arxiv.org/abs/1307.6933)。在一般势中只将局部值作为候选。混合偏导较小时，这个比值对力场误差敏感。

耦合项可能在两个转向点同时消失，在中间仍不可忽略。沿两条坐标分别取转向端点与中点，检查三乘三网格上的九个矩形。对每个矩形，计算混合差分的绝对值，除以各自的势极差与最大度量因子 $x^2+\Delta^2\cos^2 w$（柱坐标中为一）的乘积。其中最大比值为 `separation_error`，与势零点无关。`max_defect` 默认为 0.1。收紧这一上限可能排除更多高偏心率或低角动量轨道，应分轨道类型报告保留比例。矩形退化时无法检验耦合。

绝热修正非零时，各阶数使用各自的垂直作用量计算离心势垒。通过有限点检验仍无法证明可积性。绝热修正参见 [Binney 与 McMillan（2011）](https://arxiv.org/abs/1101.0747)，适用范围比较参见 [Sanders 与 Binney（2016）](https://arxiv.org/abs/1511.08213)。[Hadden（2024）](https://arxiv.org/abs/2404.16941)的局部级数适用于导引圆附近的研究，需另行控制收敛域和共振附近的小分母。本模块未实现这一方法。

## 解释变化前先检查失败原因

* `reason` 对应 `reasons` 中的索引。`valid` 标记整组作用量是否可用，`frequency_valid` 和 `angle_valid` 逐分量判断。失败的振荡量为 NaN。实测的有符号角动量仍可能可用。
* 取 8 到 512 之间的偶数 `order` 与一半的阶数比较。默认要求绝对差不超过 $10^{-6}(|J_i|+10^{-8}\sum|J|)$。相位差按 $2\pi$ 折回。导数和相位分别采用 $\max(10^{-7},10\,\mathrm{rtol})$ 作为相对与绝对容差。解析表达式的零差值不提供独立的精度信息。
* 正弦平方代换用于处理普通转向点。尺度比极端时采用对数间距。很短的区间用力的积分避免相近势值相减。径向积分区间很窄时，保留每个节点到已知转向点的位移。球坐标和柱坐标下对含离心项的净径向加速度积分，共焦坐标下由转向点的零动量条件确定分离截面上的动能。这些处理在径向速率很小时也能分辨飞行时间。在势核深处，较长的区间也可能丢失势差精度，此时用四点和八点力积分交叉检验。解析解先稳定求出变换半径超过核尺度的部分，再判定圆轨道。`harmonic_limit` 标记稳定重根以及径向振幅小于局部坐标 $10^{-6}$ 倍而使用极限雅可比矩阵的情况。此时比较的是两次曲率估计。
* 找根假定观测点所在的允许运动区间连通。应另行辨别狭窄的附加势阱。
* 可估计作用量尺度时，`low_momentum` 标记 $|L_z|\le0.1\sum|J|$。在精确共焦的扁平势中，$L_z=0$ 时可用焦轴上的约化动量区分从两焦点间穿轴的箱轨道和从焦点外穿轴的环轨道。前者的径向坐标在零处折回，后者的纬度在 $\pi/2$ 处折回。`meridional_family` 的 0、1、2 分别代表未分类、箱和环。归一化势垒的绝对值低于 $10^{-9}$ 时处于难以判断的分界附近，结果无效。一般长球坐标近似拒绝零或数值上不可分辨的 $L_z$。
* [Wright 与 Binney（2026）](https://arxiv.org/abs/2512.06519)指出，由壳轨道估计的焦距可能错置高偏心率轨道的内部势垒。这里 `barrier` 扣除方位项，检查内侧径向切线，在一般势中还检查采样到的局部极小值。以各项绝对值之和归一化。若近似解同时有低角动量与 `near_transition`（$|\mathrm{barrier}|<0.05$），则拒绝估计。这是局部警告，未通过截面构建全局临界作用量曲面。
* `near_resonance` 检查总阶不超过六的互素整数组合，条件为 $|m\Omega_R+n\Omega_z|/(|m\Omega_R|+|n\Omega_z|)\le0.01$。应单独检查缺失频率。判断捕获前应观察多个周期中的候选角组合。若持续天平动，需采用 [Binney（2016）](https://arxiv.org/abs/1608.01633)等共振方法。

### 单独检查势的精度

数值积分误差很小时，受力拟合仍可能很差。这个[光滑球模型](../examples/adaptive_potential.py)有独立的解析力和留出验证点，拟合的单极势还可用作轨道拟合所需的可积辅助势。

```python
from examples.adaptive_potential import recipe, sources
from pynbodyext.calculate import calculator_from_signature

field_plan = recipe(particles=False)
fit = field_plan(sources())
xyz = [[2, 0, 0], [9, 0, 1]]
vel = [[5, 86, 4], [16, -61, 32]]
acts = p.orbital_actions(fit, xyz, vel)
circles = p.guiding_centre(fit, xyz, vel)
passed = acts.potential_quality["passed"]
use = passed & acts.valid & acts.in_sample_bounds & acts.turning_in_sample_bounds
use &= circles.valid & circles.guiding_in_sample_bounds
print(use, circles.circle_in_sample_bounds, circles.local_circle_in_sample_bounds)

track = p.OrbitIntegration(xyz, vel, dt=1, steps=512, source=field_plan)
plan_fit = p.FitOrbitActions(source=track, toy=fit)
saved = plan_fit.to_signature(inline_array_bytes=1_000_000)
restored = calculator_from_signature(saved)
assert restored.to_signature().same_identity(plan_fit.to_signature())
```

两行作用量和导引半径的数值结果都有效。第二条轨道的估计活动范围超过验证包络，所以 `use` 只选第一行。通过 `potential_quality` 检查受力判定和 `fit_settings_id`。以下几何条件均在拟合时的原坐标系内检验。

| 逐行标志 | 须落在采样半径和高度界限内的对象 |
| --- | --- |
| `in_sample_bounds` | 当前点。轨道积分则检查初始位置、每个完成步的端点和保存的采样点 |
| `guiding_in_sample_bounds` | 导引半径对应的完整圆环 |
| `circle_in_sample_bounds` | 相同能量对应的完整圆环 |
| `local_circle_in_sample_bounds` | 当前柱半径对应的完整圆环 |
| `turning_in_sample_bounds` | 有效轨道的估计转向范围在空间中的保守包络 |

球对称势使用轨道在原坐标系中的倾角。长旋转椭球坐标下，先把纬度转成高度再比较。若各个极值在实际轨道上无法同时达到，这项保守筛选可能排除本可用的轨道。通过筛选也无法验证包络内的每个位置或给出作用量的误差上界。[自适应拟合](adaptive_potential.zh-CN.md)可在显式展开候选中设置 `symmetry="axisymmetric_even"`，直接检验关于赤道对称的轴对称势。普通 `"axisymmetric"` 会保留奇数阶项。如果在拟合后再投影，`symmetrize=True` 只保留 `source_potential_quality` 和 `source_in_sample_bounds`。普通固定势和独立旋转曲线没有拟合判定。

对积分轨道做生成函数拟合或焦距扫描时，保留输入轨迹的判定和覆盖掩码。`toy_potential_quality` 和 `toy_in_sample_bounds` 记录自适应辅助势的检验。`scan_potential_quality` 和 `scan_in_sample_bounds` 记录扫描用势在降采样前全部已保存位置上的检验。辅助势带有较大的实测数组时，可能超过简短配方的内嵌上限。对于可信配方，使用足以容纳最大数组的 `inline_array_bytes`，在同一设置下比较签名。

## 通过静态势中的轨道独立检查

```python
track = model.integrate(x, v, dt=1, steps=4096, method="yoshida4")
scan = p.scan_focal_lengths(model, track, [.5, 1, 2, 4])
fit = p.fit_orbit_actions(track, max_order=6, spectrum=True)
print(scan.choice, scan.valid, scan.coverage)
print(scan.frequency_coverage[:, :, 1], scan.frequency_scatter[:, :, 1])
print([fit.reasons[i] for i in fit.reason])
```

全程使用相同的、已对齐且不旋转的势。扫描将自动规则与固定焦距进行比较，指标为 $\sqrt{\mathrm{var}(J_R)+\mathrm{var}(J_z)}$ 除以训练段均方根半径与均方根速率的乘积。`choice` 给出前半段的最优选择（0 为自动，−1 为无候选）。后半段验证可以否决这一选择。请检查能量一致性、$L_z$ 漂移、径向极小值、向上穿越中面以及前后两段的覆盖率。降低 `min_coverage` 可能使比较偏向容易估计的相位。单看稳定性无法测出系统偏差。

在验证段（窗口 1）单独查看 `scan.mean_frequencies`、`scan.frequency_coverage` 和 `scan.frequency_scatter`。末轴依次对应三个正则坐标，各自使用频率有效的采样点。相对离散度等于总体标准差除以均值绝对值。少于两个有效点或均值为零时不定义。焦距只按训练段的作用量离散度选择。转向点附近多出的一小段区间对 $\int p\,dq$ 的影响可能很小，对求导用的 $\int dq/p$ 却可能起主导作用。[Wright 与 Binney（2026，第 3.3 节）](https://arxiv.org/html/2512.06519v2)指出，在箱轨道与环轨道交界附近，改善径向作用量未必能稳定频率。尤其要核对 $\Omega_\phi$ 的符号与大小。

依照 [Sanders 与 Binney（2014）](https://arxiv.org/abs/1401.3600)，用参考角变量拟合参考作用量的余弦修正和展开相位的正弦修正。每对 $\pm\mathbf n$ 只取一个，垂直阶数为偶数，方位阶数为零。`coefficients` 是参考作用量中 $\mathbf n\cos(\mathbf n\cdot\boldsymbol\theta_\mathrm{toy})$ 的系数。

默认参考系为按各轨道维里尺度确定的振子。传入 `toy=` 可选球对称或精确共焦势。参考势不合适时，部分样本可能超出逃逸能。应查看能量和角动量跨度、相位覆盖与步长、条件数和两类均方根残差。仅在采样充分时提升阶数。即使时间间隔较短也可能无法分辨快速近心通过。改变积分时长与采样间隔，并比较[频率图](orbits.zh-CN.md)给出的 `fit.spectrum`。谱峰可能来自谐波或组合频率。

比较 `fit.max_phase_step` 给出的各谐波实测相位步长与 `fit.toy_phase_step` 给出的三个参考基频步长。后者为该分量在采样点上的最大参考固有频率绝对值乘以采样间隔。只要有一项达到 $\pi$，就拒绝拟合。开普勒椭圆每隔 $33/32$ 周期与每隔 $1/32$ 周期到达相同的相位点。仅看展开相位和拟合残差，可能得到表面精确但发生混叠的频率。参考势不匹配也可能触发此检查。通过检查仍无法保证采样点之间的运动已被分辨。

另一个方向是通过迭代构造不变环面，再在相邻环面之间插值。[Binney、Wright 与 Vasiliev（2026 年修订稿）](https://arxiv.org/abs/2512.06512)讨论了高偏心率和近圆轨道上的改进。上面的轨道拟合只求已采样轨道的频率与作用量，无法由指定作用量生成任意相位点。

精确的作用量与角变量还要保持泊松括号。以单位质量计，令 $X=(\mathbf q,\mathbf v)$、$Y=(\boldsymbol\theta,\mathbf J)$，则雅可比矩阵 $D=\partial Y/\partial X$ 应满足 $DSD^{\mathsf T}=S$，其中 $S$ 为标准辛矩阵。[差分检验](../tests/test_action_angles.py)对六个输入方向分别作扰动，并将角差归到主值。应避开奇异坐标，比较多个步长。局部近似沿一条轨道变化很小，在相邻轨道之间仍可能不满足上述关系，尤其是在每个相空间点重估焦距时。

### 最强谱线可能是谐波

在球对称势中，令 $i$ 为轨道倾角，$\psi$ 为从交点起算的轨道面内角，则 $R^2=r^2(1-\sin^2 i\,\sin^2\psi)$。即使是倾斜圆轨道，每周也有两个柱半径极小值。下面的近圆例子中，$R$ 的最强谱线为 $2\Omega_z$。

```python
sphere = p.isochrone_potential(1e11, 2)
q = [5., 0., 0.]
vc = np.sqrt(-5 * float(sphere.acceleration(q)[0]))
u = .99 * vc * np.array([0., np.cos(.75), np.sin(.75)])
orbit = sphere.integrate(q, u, dt=1, steps=4096, method="dop853")
xyz = np.asarray(orbit.position)[:, 0]
peaks = p.naff(np.hypot(xyz[:, 0], xyz[:, 1]), dt=1, n_terms=3)
radial = p.naff(np.linalg.norm(xyz, axis=1), dt=1)
print(p.orbital_actions(sphere, q, u).frequencies)
print(peaks["omega"], radial["omega"])
```

柱半径的最强谱线为 77.39 km/s/kpc。次强线与三维半径的最强线都给出 $\Omega_R=53.20$ km/s/kpc。[回归测试](../tests/test_action_fit.py)对两种旋向都验证了生成函数拟合能恢复正则频率，同时保留坐标谱线。直接数柱半径极小值也可能复现这条谐波。在一般扁平势中，两种半径的最强线都未必对应基频。应在独立时间段内对照多条谱线和轨道相位。

## 跟踪候选共振角

在仓库根目录运行以下代码，沿用上文的轨道。示例选择 $\theta_R-2\theta_z$，不预设这条轨道处在共振中。

```python
from examples.actions_and_migration import resonant_phase

psi = resonant_phase(model, track, (1, 0, -2))
print("Phase range (rad)", np.ptp(np.asarray(psi), axis=0))
```

[示例函数](../examples/actions_and_migration.py)在固定的轴对称参考势中测量角变量。使用与积分相同的中心和轴向。对于整数三元组 $(l,m,n)$，它沿时间展开 $l\theta_R + m(\theta_\phi-\phi_p) + n\theta_z$。图案相位 $\phi_p(t)$ 来自轨道记录的初始相位与刚性转速。任一必要相位缺失或保守的相位步长上界达到 $\pi$ 时，整条轨道返回 NaN。系数为零的分量可以简并。近似参考势下，采样点之间仍可能有未分辨的变化。缩短输出间隔并延长时间窗，观察角变量是否多次往返或持续绕转，参见 [Zozulia（2026）](https://doi.org/10.1016/j.ascom.2026.101163)。开普勒椭圆的近心方向也能保持不变。仅凭角度范围小无法判定俘获。近圆轨道上的摆近似还有额外限制，参见 [Binney（2020）](https://doi.org/10.1093/mnras/staa092)。

### 用独立的截面面积交叉检验

在静止、轴对称且关于赤道面反射对称的势中，每次规则管轨道向上穿过 $z=0$ 时取样。若交点在 $(R,v_R)$ 中描出单一的完整径向回路，则所围面积为单位质量的 $2\pi J_R$。参见 [Binney（2012）的长期演化讲义](https://arxiv.org/abs/1202.3403)。[截面示例](../examples/action_sections.py)只使用一条已存轨道及其能量，要求以对称轴为 $z$ 轴。

```python
from examples.action_sections import section_actions

reference = p.isochrone_potential(1e11, 3, vertical_scale=1)
start, speed = [5, 0, 1], [30, -115, 40]
long_track = reference.integrate(start, speed, dt=1.0, steps=32768, method="yoshida4")
areas = section_actions(long_track)
target = p.orbital_actions(reference, start, speed).actions[0, ::2]
np.testing.assert_allclose(areas, target, rtol=0.001)
```

对于垂直回路，固定方位角后在 $v_R=0$ 的截面上，正则一形式只剩下 $v_z\,dz$。分别在柱半径的两个转向处检查 $(z,v_z)$ 中的回路面积。再独立使用三维半径的转向处，此时剩余的正则坐标为纬度 $b=\arctan(z/R)$ 和 $p_b=R v_z-z v_R$。投影可能引入额外的转向，须核对转向次数和四个面积是否一致。

示例对已存位置和速度做插值，检查守恒量漂移，并比较两个穿越方向和两个时间窗。每个有向回路至少需要 120 个点，四个象限都要有采样。这些门槛只适用于示范。这里的截面估计约为 83.777 和 37.284 kpc km/s，精确值约为 83.790 和 37.291。运行脚本可以分别改变步长和时长。在此冻结势中延长积分是为了检验数值恒等式。

闭合椭圆可以无限次重复经过少数交点。偏离中面的岛状回路在不同截面上也可能面积一致，但对应另一个周期。接近 1∶1 共振时，慢角可能往复振荡，两个振荡作用量也可能发生交换。不能把环绕该岛的面积直接当作普通的垂直作用量。参见 [Binney（2016）](https://arxiv.org/abs/1608.01633)。本例在覆盖不足时返回 NaN。得到有限值后也要查看截面形状，多个岛、漏记的转向和轨道族变化仍可能通过筛选。

## 求导引半径

在唯一稳定分支上求解 $J_c(R_g)=R_g v_c(R_g)=|L_z|$。顺行与逆行的半径均非负。`omega` 保留方向。`hits` 统计所有分支上的交点，包括不稳定分支。不能用排序跨越反转、平台、零速度、断开的分箱或缺失节点。请检查 `kappa` 和 `reason`。零角动量或低于 `min_lz` 时不给出解。输入速度曲线时要求 `radius` 严格递增且为正，`v_circ` 非负，可选配对的 `r_min`、`r_max` 边界。用 NaN 表示无支持的速度。

对球对称或轴对称势模型，若参考极轴严格沿模型 z 轴的正向或反向，中面势与径向力在整个圆环上恒定。直接计算导引中心时，这样的圆环只需求值一个方位。倾斜或非对称势场仍按给定的 `nphi` 求积。角向分辨率检查先于这一步优化。

在势模型中，平均径向加速度反转时，$J_c^2=-R^3 a_R$ 降到零。若 $R_0$ 为单零点，向内受力一侧的 $J_c$ 按 $|R-R_0|^{1/2}$ 增长。网格过粗可能漏掉唯一的解，也可能掩盖其他分支。采样器保留全部原始节点，对检测到的符号变化用势场求出零点区间，再按与零点的距离作对数加密。实测速度数据中的空缺仍然保留。已保存的恒星结果沿用原曲线。若旧网格漏掉了边界，请重新测量恒星特征。

解释小角动量前先查 `momentum_floor`。它取 `min_lz`、相对舍入误差下限、各力反转处最靠近零点的可分辨圆轨道角动量中的最大值。低于这一分辨极限时，看似唯一的解可能还有其他分支。网格仍可能漏掉一整段向内或向外受力区。应改变基础节点与势模型分辨率并检查力场。若依赖曲线斜率，还应独立检查 $\kappa^2=R^{-3}dJ_c^2/dR$。可分辨的力反转也可能源自势展开的截断。

| 字段 | 含义 |
| --- | --- |
| `epsilon` | 相同比能量下的 $L_z/J_c(E)$。需要示踪粒子的势和唯一的稳定圆轨道能量匹配。 |
| `epsilon_local` | $L_z/[R v_c(R)]$。可由速度曲线得到。数值能超过 1，不能据此判断逃逸。 |
| `offset` | 瞬时有符号的 $R-R_g$。 |
| `epicycle_amplitude` | $\sqrt{(R-R_g)^2+(v_R/\kappa)^2}$。使用线性近似前应先检查 `epicycle_fraction`。 |

`valid`、`circularity_valid` 与 `local_valid` 分别对应三项测量。即使等能量匹配明确，导引半径仍可能分辨不足。在有限势核中，圆轨道能量可能已舍入成同一个值，此时角动量曲线仍可能分辨导引半径。划分星族请参阅[恒星分解](stellar_decomposition.zh-CN.md)，跨时刻比较请参阅[径向迁移](migration.zh-CN.md)。

### 从粒子测量盘面圆速度

实测曲线已经固定了平面、粒子选择和采样。反解导引半径前，在[测量曲线](fields_and_dynamics.zh-CN.md)时设置 `nphi`。引力源和示踪粒子须位于同一已定心参考系，盘面位于 xy 平面。下例使用编译好的引力求解器和上文可复现的粒子球。

```python
from examples.adaptive_potential import sources
from pynbodyext.calculate import Bin1D, Pipeline

rings = Bin1D("rxy", edges=np.linspace(0, 12, 49).tolist())
config = dict(method="midplane", softening="200 pc", nphi=32)
curve = p.RotationCurve(rings, **config)
speed = rings[rings.queries.rotation_curve(**config).v_circ]
test = p.GuidingCentre([[2, 0, 0], [7, 0, 1]], [[0, 80, 0], [0, -60, 5]], source=curve)
out = Pipeline({"curve": curve, "speed": speed, "guide": test})(sources())
np.testing.assert_allclose(out["curve"]["v_circ"], out["speed"])
assert out["guide"].valid.all() and not out["guide"].circularity_valid.any()
print(out["guide"].guiding_radius)
```

固定半径、引力求解器和软化长度，从坐标轴的四个方向开始，逐次加倍方位采样数。四重对称结构在四点采样下可能看起来恒定。只在共同有效的行上比较半径，另行统计新增和丢失的解。分别检查径向间距和求解器设置。在强棒系统中，这样的方位平均定义了一条参考曲线，不能证明示踪粒子沿圆轨道运动。

### 用轨道库比较不同相位

在静止轴对称势中，$L_z$ 守恒。可以将初始的 `epsilon` 与[轨道库](schwarzschild.zh-CN.md)中的 $\langle L_z\rangle/J_c(E)$ 比较。

```python
field = p.isochrone_potential(1e11, 2)
q0, v0 = [5, 0, 1], [30, -115, 40]
starts = p.orbit_starts(q0, v0)
lib = p.build_library(field, starts, dt=0.5, steps=512, method="yoshida4")
g0 = p.guiding_centre(field, q0, v0)
assert lib.valid[0] and g0.circularity_valid[0]
np.testing.assert_allclose(lib.epsilon, g0.epsilon, atol=1e-7)
sample = lib.replay(inertial=True)
phases = p.orbital_actions(field, sample.position, sample.velocity)
print(g0.epsilon, g0.epsilon_local, lib.circularity)
```

这条逆行轨道的两种同能量估计均约为 −0.783。按起点当地圆速度归一化得到 −0.601。轨道库的 `circularity` 是按保存的时间序列求出的 $\langle L_z\rangle/\sqrt{\langle r^2\rangle\langle v^2\rangle}$，使用三维半径和速率，约为 −0.738。图案旋转时，轨道库不提供 `epsilon`。只在有效轨道上比较相位，按 `sample.orbit_index` 找到起点行。同一条轨道的不同相位不能当作迁移历史中的独立恒星 ID。
