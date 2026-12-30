# 从快照到轨道频率图

[English](orbits.md) · [测量索引](../pynbodyext/properties/README.zh-CN.md) · [数值方法选择](adr/0073-snapshot-orbits.zh-CN.md)

要从同一批轨迹重建密度、视向速度分布或非负轨道权重，请看[固定势轨道叠加](schwarzschild.zh-CN.md)。

没有模拟数据时，运行
`uv run --no-sync python examples/orbits.py --output .cache/orbits-demo`。
[示例](../examples/orbits.py) 构建一个三轴星系，写入 `model.npz`，读回模型后
生成 `lines.csv` 和 `map.png`。表中还提供步长减半后的复测结果。请选择新目录。
已构建原生引力模块时，可加
`--direct` 检查初始加速度。

可用[自适应展开](adaptive_potential.zh-CN.md)在指定物理点上比较分辨率。拟合未达标
或轨迹超出检验样本范围时，不给出轨道族标签。
`lines.relation_stability((1,-1,0), repeat)` 可检查分时间窗与重复测量的失谐范围。
[谐振子对照](adaptive_validation.zh-CN.md)区分相位和能量误差。

## 从已定心的快照开始

把 `sim` 整理到同一物理参考系中。绕星系中心展开周期坐标，减去中心位置和
整体速度，将盘法向对齐 +z。产生引力的质量选区和测试粒子可以不同，记得按需
纳入气体。示例假设恒星选区已剔除风粒子。分析时请另存中心、减去的速度、
取向、选区半径和示踪粒子 ID。势模型只描述所给坐标中的引力势。

```python
import numpy as np
from pynbodyext import properties as p

field = p.fit_potential(sim)
field.save("galaxy.npz")
field = p.PotentialModel.load("galaxy.npz")
stars = sim.star[:32]
track = field.integrate(stars, dt=1, steps=4096, method="dop853")
fm = track.frequency_map(n_terms=3)
print(track.max_relative_error, fm.omega, fm.diffusion)
points = fm.plot()
```

也可以直接传数组，使用 `p.fit_potential(positions, masses)` 和
`field.integrate(q, v, dt=1, steps=4096)`。无单位的长度、质量、速度、时间、
角速度和角度分别按 kpc、Msol、km/s、Myr、km/s/kpc 和弧度解释。快照列需要
单位。接口使用已有的宇宙学换算因子转换显式单位，保留原数组。

## 选择并检验引力势

| 接口 | 适用范围和限制 |
| --- | --- |
| `fit_potential` | 实球谐全局展开，支持非轴对称结构。默认 `basis="hernquist"` 有中心尖点。中心密度有限时可尝试 `basis="plummer"`。 |
| `fit_cylindrical_potential` | 在柱面环上采样软化势，保留方位谐波并用双三次样条插值。适合薄盘，也可用于有界区域内的全部质量。 |
| `direct_field` | 对少量独立测点或短时积分直接求和。软化长度可以共用，也可以逐源指定。计算开销与源和测点数量的乘积成正比。 |
| `particle_field` | 复用固定粒子场。孤立场可选 `method="fmm"`，完整的周期质量模型可选周期求解器并明确盒长。 |

两个粒子场接口都返回可调用对象。例如先用
`field = p.particle_field(sim, method="fmm", softening="100 pc", multipole_order=5)`
准备场，再用 `phi, acc = field(q)` 求值，或传给 `integrate_orbit`。裸长度按物理 kpc
解释，无单位的力容差按 (km/s)²/kpc 解释。独立测点不排除任何源，可能重合时应取正的
软化长度。周期求解器会重复给定源模型，无法补全局部样本的外部环境。坐标系固定在
物理坐标中。请分别检查场精度与积分步长。势零点和网格插值的限制见
[粒子引力](../pynbodyext/gravity/README.zh-CN.md)。

构建[轨道库](schwarzschild.zh-CN.md)时，将同一个场传给 `start_space` 和
`build_library`。`particle_field` 与 `direct_field` 都按内容标识引力场。
使用 FMM 时，示踪粒子分批可能改变共用的局部展开。若希望改变分批后发射点的势
保持不变，可设 `block_size=1`。

静态网格场可用 `assignment="pcs", gradient="potential"` 对同一个三次插值势
求导。缩短时间步长，检查同一段轨道上的能量变化范围。还要用参考解检查瞬时力。
即使近似势内能量保持不变，插值误差仍可能改变轨道。自引力的默认网格梯度保持
成对反对称性。

对已拟合的模型，`field.evaluate(q)` 接受形状为 (..., 3) 的坐标，返回比势能 (km/s)² 和
加速度 (km/s)²/kpc。单独求值可用 `field.potential(q)` 或 `field.acceleration(q)`。
反复求值时可先调用一次 `evaluate = field.compile()`。后续修改源数组不会
影响已准备好的权重。每次积分只准备一次势。球谐拟合及已存模型的求值都可
在没有原生扩展时运行。给 `compile` 指定 `backend="numpy"` 或
`backend="native"` 可核对两种求值实现。直接求和与柱谐拟合需要原生引力模块。
带版本号的系数文件拒绝对象数据，保存时只创建新文件，拒绝覆盖已有路径。

### 球谐阶数和归一化

给定尺度 `a`，最低阶势分别为 −GM/(r+a) 和 −GM/√(r²+a²)。默认用所选粒子的
离散半质量半径分别乘以 1/(1+√2) 或 √(2^(2/3)−1) 得到 `a`。可显式设置
`scale_radius` 检验敏感性。拟合得到的单极系数可能与选区质量不同。投影过程
不对粒子施加软化。在尖点处，单极项取对称导数，同时保留正则偶极力。

默认最高阶 `nmax=8, lmax=4`，包含第零阶，共有 9 × 25 个质量系数。
ℓ 阶从第 ℓ² 列开始（列号从零起算），依次为带谐项与 m=1 到 ℓ 的余弦和正弦项。
实球谐函数在球面上的均方值为一。`symmetry="axisymmetric"` 只保留 m=0，包含奇数阶项。
计算[作用量](actions.zh-CN.md)时，`"axisymmetric_even"` 只保留偶数阶的 m=0，另加中面反射对称。
`"triaxial"` 对每个坐标平面施加反射对称，默认 `"none"` 保留全部模式。
高阶可能放大粒子噪声，请比较多组尺度和阶数。

### 叠加盘与晕

下面的双分量示例只选取暗物质和恒星。有其他质量分量时，使用同一参考系，
每个分量只加一次。柱谐分量会将组合势的有效范围限制在网格内，积分的中间
子步也须留在网格内。

```python
r = np.r_[0, np.geomspace(0.06, 40, 72)]
z = np.geomspace(0.04, 40, 42)
grid = dict(radii=r, heights=np.r_[-z[::-1], 0, z], softening=0.25, mmax=4, nphi=32)
halo = p.fit_potential(sim.dm, nmax=12, lmax=4)
disc = p.fit_cylindrical_potential(sim.star, **grid)
combined = halo + disc
```

默认 `theta=0` 直接求和。源数较多时可试用 `theta=0.35` 等树张角，并重新核对
加速度，尤其要检查轴线附近。相邻势值间的细小扰动可引起很大的导数误差。
固定 `mmax`，增大 `nphi` 检查方位混叠，加密两条节点数组并核对边界。
网格必须包括 R=0、跨过 z=0，每个方向至少四个严格递增的节点。按方位角
均匀采样，满足 `nphi > 2*mmax`。网格外不做外推。
显式网格支持最高 128 阶。使用高阶时也应增加下游圆轨道曲线的方位采样，
并用新的验证环检查力。参见[方位分辨率诊断](adaptive_potential.zh-CN.md)。

柱坐标势采样的 `fit_cylindrical_potential` 和 `CylindricalExpansion` 可以显式指定
`method="direct"`、`"tree"` 或 `"fmm"`。不指定方法时保留原有规则，省略 `theta`
或取零时直接求和，取正值时用树。显式选择树或 FMM 时默认开角为 0.5。
沿用隐式选择和默认三阶展开时，配方键和归档组件的布局保持原样。
显式选择求解器或使用非默认阶数时，配方与归档会记录这些设置。

### 匹配软化核

`direct_field` 与 `fit_cylindrical_potential` 应采用相同的 `kernel` 和
`softening`。两者默认均为 `kernel="plummer"`。选择 `kernel="spline"` 时，
请传入**完整支撑半径** h。三次样条软化核在 h 处恢复牛顿引力，中心势为
−2.8 GM/h。如果快照按中心势定义等效的 Plummer 长度 ε，可传入
`softening=2.8 * eps`。请先核实长度约定。匹配中心势后，两种核的力剖面仍有差别。

例如，所有引力源的 ε 都为 0.3 kpc 时，可以这样设置。

```python
law = dict(kernel="spline", softening=2.8 * 0.3)
compact = p.fit_cylindrical_potential(sim, **(grid | law))
direct = p.direct_field(sim, **law)
```

柱坐标拟合的每个分量共用一个软化长度。若有多个长度，按长度划分互不重叠的
引力源组，分别拟合后将势相加。每份已保存的网格必须包含采样时采用的核。双三次插值与球坐标
基底 `basis="plummer"` 均独立于此选择。

### 与直接引力核对

用相同的质量和物理参考系，在独立测点对比。覆盖预期近心点和离盘面较远的
位置。可以先检查一条径向线，再构建更广的验证集。

```python
probe = np.geomspace(0.1, 20, 32)[:, None] * [1.0, 0.0, 0.0]
reference = p.direct_field(sim, softening=0.25, threads=2)
_, truth = reference(probe)
norm = np.linalg.norm(np.asarray(truth), axis=1)
error = np.linalg.norm(np.asarray(field.acceleration(probe) - truth), axis=1)
print(np.percentile(error[norm > 0] / norm[norm > 0], [50, 95]))
```

软化基准只检验一种引力约定。与未软化展开的差异还包含平滑方式的影响。
截取的选区没有包含外部质量和宇宙学演化。加速度接近零时也要检查绝对误差。

## 设置时钟和参考系

积分包含两个端点，返回惯性系 `position` 和 `velocity`，即使只有一条轨道，
形状也为 (T, N, 3)。`stride` 必须是 `steps` 的正因数，有符号输出间隔为
`dt * stride`。负 `dt` 可反向积分。接续旋转势轨道时，除末端位置和速度外，
还需传入 `start=track.time[-1]`。

- `leapfrog` 在两次半步速度更新之间推进位置。将 `dt` 减半、`steps` 加倍，
  在固定时长下检验收敛。
- `yoshida4` 对称复合三个子步，其中包含负子步。
- `dop853` 的内部步长不超过 |dt|，按指定时刻插值输出。`accepted_dt` 记录
  有符号的内部步长。默认 `rtol=1e-9` 和 `atol=1e-11`，数值单位为 kpc 和
  km/s。整批轨道共用误差范数，难积分的轨道可单独复算。

刚性势整体绕 +z 旋转，转角为 `phase + pattern_speed * t`，已包含物理时间
换算。快照中已有恒星棒的朝向。初始时刻保持 `phase=0`，将实测方向作为
`bar_angle` 传给分析步骤。这样只改变诊断坐标轴。

```python
bar = p.DehnenBar()(sim.star)
if bar.detected:
    rotating = field.integrate(stars, dt=1, steps=4096, method="dop853",
                               pattern_speed=bar.pattern_speed)
    q_bar, v_bar = rotating.in_frame(bar_angle=bar.angle)
    candidates = rotating.frequency_map(bar_angle=bar.angle, classify=True, n_terms=3)
```

旋转系速度先从惯性系速度减去 Ω × r，再旋转。角动量可以变化。静态势检查
`energy`，旋转势检查 `jacobi` = E − Ω Lz。`invariant_error` 记录有符号偏差。
`max_relative_error` 是所有完整步中最大绝对偏差除以初始守恒量的绝对值，
包含自适应接受步的终点和输出样本。分母为零时给出 NaN。还可查看
`max_absolute_error` 和 `force_evaluations`。较小的守恒误差无法保证相位精度。
冻结或刚性旋转的势也不预测模拟后续的真实演化。

自定义势可用 `p.integrate_orbit(callback, q, v, dt=1, steps=4096)`。
回调接收以 kpc 为单位的 (N, 3) 坐标，按前述单位返回势 (N,) 和加速度 (N, 3)，
并保持输入不变。直接求和基准也使用这一接口。

## 解读频率图

`p.naff(signal, dt=1, n_terms=3)` 接受等间隔的实数或复数样本。`frequency`
表示每 Myr 的周期数，`omega` 单位为 km/s/kpc。以首个样本为时间原点，
将各项 `coefficient * exp(2π i f t)` 相加并加上常数项即可重建复信号。
实信号取实部。复信号保留旋转方向，例如可在选定参考系中传入 `x + 1j*y`。
用补零傅里叶谱的峰初始化连续频率上的加窗投影，再细化频率并联合拟合所有
振幅和常数项。

`p.frequency_map({"time": t, "position": q})` 接受惯性系等间隔序列，
q 的形状为 (T, 3) 或 (T, N, 3)。分类时加上 `velocity`，旋转势分析时
还应给出 `pattern_speed` 和 `phase`。至少保留 32 个样本，且半窗口样本数
必须大于所求谱线数的三倍。要区分邻近频率，应保留更多样本。输出间隔和
总时长都需检查。只凭已有样本无法诊断高于奈奎斯特频率的混叠。

- `fm.omega` 给出各笛卡尔轴上最先提取的可解析谱线，形状为 (N, 3)。两个峰强度
  相近时，联合拟合后提取顺序靠后的谱线可能有更大振幅。谱线可能包含谐波
  或组合频率。`fm.ratios` 使用 Ωx/Ωz 和 Ωy/Ωz。平面轨道可用
  `fm.plot(plane="xy")`。颜色表示相对漂移的常用对数，设有数值下限。
  无法解析的频率保留为 NaN。
- `fm.diffusion_by_axis` 比较互不重叠的前后两段，样本数为奇数时舍去中点。
  单轴漂移是 |Ωlast − Ωfirst|/Ωfirst。`fm.diffusion` 取两段及全时段均能
  解析的轴上的最大漂移。默认 `min_cycles=3` 要求每个测量窗口至少覆盖三个频率格。
- 令 `n_terms` 大于一，可检查 `lines_first`、`lines_last`、`amplitudes_first`
  和 `amplitudes_last`。若两段的主峰相距超过一个频率格，且各自都能在另一段
  的一个频率格内匹配到次强谱线，`possible_line_switch` 会标出这一情况，保留
  原始漂移值。拍频、噪声、数值误差和谱线强弱交换都可能表现为频率扩散。
- `fm.resonances[i]` 列出绝对值之和不超过指定上限的互素整数三元组 k。
  `fm.detuning[i]` 给出 |k · Ω|/Σ|kᵢΩᵢ|。缺失频率对应的系数必须为零。
  解释小失谐量前，先检查不同窗口和积分设置下的稳定性。

### 用柱坐标检查棒区轨道

通过 `fm = track.frequency_map(cylindrical=True, n_terms=3)` 和
`fm.plot(plane="cylindrical")` 对比 Ωφ/ΩR 和 Ωz/ΩR。对应的
`fm.cylindrical_ratios` 仅需位置和时间，启用分类也会得到这些测量。
图中颜色仍表示笛卡尔频率的漂移。

ΩR 是从柱半径最先提取的可解析谱线。半径近乎不变时，两个比值都记为缺失。
Ωφ 是所选坐标轴中 x + i y 的有符号谱线。刚性旋转势的默认分析系
已经随模式旋转，再减去模式速度会重复扣除。此时 Ωφ/ΩR 接近 +0.5
可用于检查顺行的二比一运动。仍需核对具体谱线和轨道形状，复信号的主峰
可能偏离平均方位角速度，单一频率比也无法证明共振俘获。

### 每次只改变一个条件

保持示踪粒子次序、初值、积分时长、坐标轴和频率分析选项一致。沿用第一个静态势
例子，改变误差容限并保留原输出间隔。

```python
tighter = field.integrate(stars, dt=1, steps=4096, method="dop853", rtol=1e-10, atol=1e-12)
repeat = tighter.frequency_map(n_terms=3)
comparison = repeat.compare(fm, tolerance=0.01)
agree = comparison["agree"]
print(agree.sum(), len(agree))
print(comparison["possible_line_switch"].any(axis=1))
```

这里以 `repeat` 为相对变化的基准，要求三个轴的主频都在 1% 内一致。
平面样本可指定 `axes="xy"`。参与比较的谱线缺失时，该条轨道无法通过。
调用 `compare` 前请核对示踪粒子的身份与顺序。该方法检查轨道数量和参考系，
并按两次测量中较宽的频率格，标记两个全时段频谱中相互匹配的主次峰。
`possible_line_switch` 标记可能的换峰，保留原始频率变化。两张图均已分类时，
`comparison["family"]` 会暂缓给出不一致或存在歧义的候选标签。

检查输出采样时，对**同一条**
轨道隔点取样再分析。检查势模型时，分别改变径向尺度、展开阶数、网格间距或
每圈的方位采样数，再对相同的示踪粒子积分。守恒量误差小仍可能对力场模型敏感。
这些检查衡量多次计算间的差异，分段漂移则衡量单次计算内的变化。

### 可选的轨道族候选标签

设置 `classify=True` 启用运动学判据。轨道需要至少两个有空间延展的方向，
所有有变化的轴的双窗口漂移均不超过 5%。检测到可能的谱线强弱交换时也暂缓分类，
检查这一项需请求多条谱线。对积分结果，相对守恒误差非有限或
超过 `max_drift=0.001` 时不赋予轨道族标签。外部序列如果没有守恒量诊断，
只做运动学检查。

- `box` 要求三个轴的绝对环流比例 |ΣL| / Σ|L| 均不超过 0.3。
- `tube` 要求主环流轴的绝对环流比例至少为 0.95，两条垂直方向的频率在 2% 内一致。
- `x1-related` 候选是旋转系中的顺行 z 管轨道。投影均方根轴比不超过 0.7，
  长轴与 x 轴的夹角不超过 15°，径向主频与 x + i y 的有符号主频绝对值的
  两倍在 2% 内一致。这些谱线可能不同于真正的基本频率。方位谱线还须与棒的
  旋转方向同号。

证据不足时保留 `unclassified`。这些操作性判据不能证明混沌、共振俘获或
周期轨道族归属。环流与形状的作用可参阅
[Valluri 等（2016）附录 B](https://arxiv.org/abs/1512.03467)，频率分析见
[Laskar（2003）](https://arxiv.org/abs/math/0305364)。

## 复用计算图

`PotentialExpansion` 和 `CylindricalExpansion` 在当前选区拟合。
`OrbitIntegration` 和 `OrbitFrequencies` 是单源后处理器。下例沿用前述双分量
设置中的 `grid`。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter

h = p.PotentialExpansion(nmax=12, lmax=4).filter(FamilyFilter("dm"))
d = p.CylindricalExpansion(**grid).filter(FamilyFilter("star"))
total = h + d
orbit = p.OrbitIntegration([4, 0, 0], [0, 110, 10], dt=0.5, steps=8192, source=total)
analysis = p.OrbitFrequencies(source=orbit, n_terms=3)
plan = Pipeline({"model": total, "track": orbit, "map": analysis})
```

为整个积分过程选择能留在网格内的初值，再运行 `plan(sim)`。配方记录显式初值。
轨道很多时，可先保存一次模型，再直接分批积分。三个结果都支持已有的可移植
结果库。配方和存储重放见[工作流测试](../tests/test_orbit_workflow.py)。
