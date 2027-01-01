# 六维相空间密度与混合

[English](phase_space.md) · [测量索引](../pynbodyext/properties/README.zh-CN.md) · [示例](../examples/phase_space.py) · [设计决策](adr/0074-phase-space.zh-CN.md)

两个速度流可以穿过同一空间位置，速度空间中间却存在低密度区。测量单位
$d^3x\,d^3v$ 内的质量便能分辨这种间隙。空间密度和 $\rho/\sigma^3$
会丢失这部分信息。这里估计的是给定局部分辨率下的粗粒化分布函数。

## 测量单个粒子群

设 `stars` 为选好的恒星样本。准备带物理单位或可换算单位的 `pos`、`vel`
和正的 `mass`。先排除风粒子、展开周期边界并选定速度约定。跨帧使用一致的
物理 kpc 和 km/s。若孔径切断了流，邻居也会随之缺失。

```python
import numpy as np
from pynbodyext.properties import PhaseSpaceDensity

field = PhaseSpaceDensity()(stars)
print(field.f.units, field.valid.mean())
print(np.nanmedian(field.neff), np.nanmedian(field.support_volume))
grid = np.r_[0, np.geomspace(1e-5, 1e4, 91)]
curve = field.distribution(grid)
print(curve.excess_mass, curve.unresolved_mass)
print(curve.max_volume_fraction[0])
```

`f` 的单位是 $M_\odot\,\mathrm{kpc}^{-3}(\mathrm{km/s})^{-3}$，行序与
`stars` 相同。上面的阈值仅供示范。初次查看可用 `field.distribution()`，
它会取零和覆盖当前样本的对数阈值。比较不同粒子群前请固定一组物理阈值。

将归约绑定到同一个密度计算器，即可共享上游计算并在存储中保留两种结果。

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import PhaseSpaceDistribution

density = PhaseSpaceDensity(k=32, workers=4)
tails = PhaseSpaceDistribution(grid, source=density)
plan = Pipeline({"particles": density, "curve": tails})
result = plan.run(stars)
assert result.value["curve"].excess_mass.shape == grid.shape
```

直接传数组时使用 `phase_space_density(x, v, mass)`，形状依次为 (N, 3)、
(N, 3) 和 (N,)。裸数的单位依次为 kpc、km/s 和太阳质量。还可传入两个
(Q, 3) 数组，在同一参考系下批量查询任意探针。

```python
from pynbodyext.properties import phase_space_density

x, v, m = stars["pos"], stars["vel"], stars["mass"]
probe = phase_space_density(x, v, m, query=(x[:10], v[:10]), batch_size=512)
assert probe.mass is None
```

独立探针允许使用全部源粒子，即使坐标完全重合。估计粒子自身的密度时省略
`query`，以按行号排除自身。独立探针没有可用于积分的粒子质量和相体积元。

## 选择和核对分辨率

| 设置 | 含义 |
| --- | --- |
| `metric="adaptive"` | 正则化局部协方差，可描述位置与速度的相关性及倾斜的速度椭球。 |
| `metric="block"` | 局部位置和速度各有一个尺度，两个三维子空间内分别各向同性。 |
| `metric="global"` | 每个子空间使用全局均方根尺度，每次输入都会重新估计。 |
| `metric=(2, 120)` | 固定 2 kpc、120 km/s 两个尺度，也可传带单位的量。带宽仍会自适应。 |
| `k=32` | 决定支撑边界的邻居阶数。可用 16、64 做分辨率对照。 |
| `leaf_size=256` | 共享局部度量的目标粒子数上限。重复坐标可能导致提前停止划分。 |
| `batch_size=4096, workers=1` | 同时查询的数量上限和请求的 CPU 工作线程数。 |

自适应划分比较位置和速度两个三维子空间的粒子计数熵，在熵较低的子空间中，
沿跨度最大的坐标在中位数附近二分。每个叶结点计算协方差 $C$。矩阵 $B$
在每个子空间的三个对角元上使用该子空间的平均方差。自适应协方差为
$0.95C+0.05B$，分块度量直接用 $B$。局部某一子空间完全退化时，
采用该子空间的全局尺度进行正则化。几何由粒子计数决定，核内按实际质量加权。

近邻搜索可以跨越所有叶结点。可选原生实现为不同度量复用一棵树。
数组实现会针对每个用到的度量，在变换后的全部样本中搜索，大样本会较慢。
两条路径都不构造完整的粒子对距离矩阵。工作线程数不改变搜索规则和输出顺序。

设 $L$ 将白化坐标映回物理坐标，$h$ 是白化坐标中到第 k 个邻居的距离，则

$$
V_h=\frac{\pi^3}{6}h^6|\det L|,\qquad
f=\frac{\sum_{r_i<h} w_i}{V_h},\qquad
N_{\rm eff}=\frac{(\sum_i w_i)^2}{\sum_i w_i^2}.
$$

默认二次核使用 $w_i=4m_i(1-r_i^2/h^2)$，`kernel="tophat"` 使用 $w_i=m_i$。
两者均不计边界。距离互异时有 k−1 个内部邻居，等距和不等质量会进一步降低
有效邻居数。`support_volume` 是 $V_h$。`position_width` 和 `velocity_width`
是各子空间内投影半宽的均方根。`axis_ratio` 在消去两个局部尺度后报告各向异性。

粒子自身估计至少需要 k+1 个粒子，独立探针至少需要 k 个源。零带宽、内部权重为零
或经验尺度缺失会使密度为 NaN。归约前请查看 `valid`。固定度量也能平滑冷薄层，
此时结果依赖横向分辨率。没有对截断边界做体积修正。解释高密度尾部前请检查孔径、
坐标定向、度量和分辨率的影响。

## 解读分布

每个已解析粒子代表的相体积为 $m_i/f_i$。在阈值 $f_0$ 上，
`mass_above`、`volume_above` 和 `count_above` 使用严格不等式 $f_i>f_0$。
区间 $(t_j,t_{j+1}]$ 的质量和相体积分别为 `bin_mass[j]` 和 `bin_volume[j]`。
求每 dex 的分布时，跳过从零开始的区间，再除以 $\Delta\log_{10}f$。超额质量为

$$
D(f_0)=\sum_{f_i>f_0}m_i\left(1-\frac{f_0}{f_i}\right).
$$

它具有质量单位，在零处等于已解析质量，随阈值单调不增且为凸函数，在样本最高密度处为零。
计算从高往低累加非负贡献，即使低密度物质占绝大部分质量，也能保留较小的高密度尾部。
已有数组可直接用 `phase_space_distribution(f, mass, grid)`。
缺少密度的粒子只计入 `unresolved_mass`。

孤立粒子的 $f_i$ 可能很小，因而主导相体积。对每个阈值，`max_volume_fraction`
给出尾部中最大的单粒子 $m_i/f_i$ 除以 `volume_above` 的比值，尾部为空时为 NaN。
请结合 `count_above` 检查低密度截断的影响。这里的占据相体积与近邻搜索的
`support_volume` 有区别，邻居充足的核也可能覆盖极大的区域。两个诊断量都保留
全部粒子的贡献。混合历程的每个时刻也可查看这一占比。

在已测得的密度场上，只改变一个 $f_i$ 就可能让样本最大值任意增大，而任一阈值处的
$D(f_0)$ 变化至多为 $m_i$。这个界限假设其他估计值保持不变。若改变源粒子并重新拟合，
许多邻近粒子的估计值也可能改变。

## 追踪同一批 ID

每帧使用相同的 `ParticleSample`。尽量选择足够宽的区域，保留离开原孔径的粒子。
若要研究新生恒星，查询列表还应包括后期的 ID。下例中 `early` 和 `late` 是两帧恒星样本，
具有唯一 ID 和无量纲形成尺度因子 `aform`。两次观测的宇宙尺度因子分别为 0.6 和 1.0。

```python
from pynbodyext.properties import ParticleSample, PhaseSpaceMixing

ids = sorted(set(map(int, early["iord"])) | set(map(int, late["iord"])))
sample = ParticleSample(ids, fields={"mass": "Msol", "aform": "1"})
mix = PhaseSpaceMixing({10: sample(early), 20: sample(late)})
old = mix.measure(grid, formed=(0, 0.6), mass_reference=10)
young = mix.measure(grid, formed=(0.6, 1), membership="available")
print(old.present.sum(axis=1), old.used.sum(axis=1), old.reasons)
print(old.current_mass, old.tracer_mass, old.median_neff)
if all(reason is None for reason in old.reasons):
    delta = old.change(10, 20, normalized=True)
    print(delta.min(), delta.max())
```

用整数集合取并集，即使两帧分别使用有符号和无符号整数，也能精确保留大 ID。
形成区间左开右闭。即使形成记录的差值在容差内，同一 ID 在所有观测帧中的区间归属也必须一致。
采样记录了单精度换算比例时，先在原字段单位中舍入阈值。旧样本若已升精度且没有这项记录，需重新采样才能恢复。
采样物理形成时间后，可传
`formation_field="tform"` 和 `formed=("0 Gyr", "4 Gyr")`。
早先不在孔径内的粒子可能来自外部，识别新生恒星要使用形成信息。

对于已保存的主分支，将 `sample` 加到 `tree.study(calculations={"stars": sample})`。
运行或重载研究表后调用 `PhaseSpaceMixing(table, "stars")`，也可传入
`particle_trajectories(...)` 的结果。快照顺序、缺失原因和固定引用会保留。
快照映射中用 `None` 表示已知缺帧，不对缺失值做插值。

- `membership="common"` 取所有有效观测帧的 ID 交集。用 `present` 检查成员损失，
  用 `used` 检查实际交集。交集可能偏向留在孔径内的粒子，可扩大数据范围找回初始成员。
- `membership="available"` 逐帧使用实际观测到的成员。成员变化的粒子群，包括新生星，
  可以建立自己的高密度尾部。
- `mass_reference=10` 在密度估计和积分中同时固定粒子质量。默认两者均使用当前质量。
  历史记录保留两种质量总和。`fraction` 是每帧的 D 除以该帧的示踪质量。
- 缺帧、空样本、邻居不足或部分未解析时，该帧曲线为 NaN。`change(before, after)`
  要求两个端点均已测得，返回以质量为单位的后期减前期之差。用 `normalized=True`
  取得 D/M 的差。

## 结合棒和潮汐结构诊断

暗物质用独立的样本和 `fields={"mass": "Msol"}`。研究潮汐遗迹时根据独立确定的前身
成员挑选 ID，并在更大区域内追踪。选择支撑棒的恒星需要独立的[轨道检验](orbits.zh-CN.md)。
对示踪顺序相同的两次频率测量，先核对频率一致性和可能的谱线交换，再保留候选 ID。

```python
# first_map and repeat_map refer to the same tracers and rotating axes.
stable = first_map.compare(repeat_map, tolerance=0.01)
tags = np.asarray(tracer_ids)[stable["family"] == "x1-related"]
tagged = mix.measure(grid, ids=tags, mass_reference=10)
print(tagged.used.sum(axis=1), tagged.reasons)
```

`mix.measure` 单独拟合选出的粒子群。稀疏轨道子样本仅代表采样到的质量。
若要计算这些粒子在某帧全部 `stars` 所构成的背景场中的贡献，请保留已有的密度估计，
再将候选 ID 与场中的行对齐。

```python
from pynbodyext.util.arrays import match_ids

indices, found = match_ids(stars["iord"], tags)
if len(found) != len(tags):
    raise ValueError("Expand the selection to cover all tagged IDs.")
ambient = field.distribution(grid, rows=indices)
```

这里每一项使用背景场的密度和候选粒子自身的质量。只有同一背景场上互不重叠的
粒子集合的贡献才可以直接相加。后续各帧沿用相同的质量约定、ID 和密度网格。

高 f 本身不能判定棒轨道俘获。用 D 解释混合要求适当的粗粒化和封闭的无碰撞粒子群。
采样误差、选择效应、恒星形成和分辨率演化都能使观测曲线升降。
物理解读前先比较几种 k 和度量。[独立示例](../examples/phase_space.py) 检查已知的
相体积缩放，也包含一批新生星。

## 用可逆运动检验平滑的影响

从一个快照出发，让粒子以恒定速度自由漂移一小段时间，固定成员和质量。
变换 $x'=x+v\Delta t$、$v'=v$ 可逆且雅可比行列式为 1，连续分布的精确 D
在所有阈值上均保持不变。重新估计时，邻居、分区和平滑椭球都可能改变。

```python
from pynbody.units import Unit

x = np.asarray(stars["pos"].in_units("kpc"), dtype=float)
v = np.asarray(stars["vel"].in_units("km s^-1"), dtype=float)
m = stars["mass"].in_units("Msol")
scale = Unit("km s^-1 Myr").ratio("kpc")
fractions = {}
for dt in (0, -5, 5):
    trial = phase_space_density(x + (dt * scale) * v, v, m, k=32)
    if not trial.valid.all():
        raise ValueError("Unresolved drift control")
    tail = trial.distribution(grid)
    fractions[dt] = np.asarray(tail.excess_mass / tail.resolved_mass)
print(fractions[5] - fractions[0], fractions[-5] - fractions[0])
```

正、反向漂移都从原位置开始，保留漂出初始孔径的粒子。按需要检验的位移选取
漂移时间，单位为 Myr，并对照多组度量和 k。如果这种可逆运动也产生了相近幅度
的偏移，仅凭测得的下降很难判断是否发生混合。这个对照只探查对特定形变的
敏感性，不宜用它扣除偏差或估计置信区间。

## 方法文献

[Ascasibar & Binney (2005)](https://arxiv.org/abs/astro-ph/0409233) 讨论二叉划分。
[Sharma & Steinmetz (2006)](https://arxiv.org/abs/astro-ph/0507550) 介绍熵选择和各向异性核。
[Maciejewski 等 (2009)](https://arxiv.org/abs/0810.0504) 比较局部度量。
[Dehnen (2005) 第 6 节及式 41](https://arxiv.org/abs/astro-ph/0504246) 给出粒子估计量并讨论分辨率限制。
