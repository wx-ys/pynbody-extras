# 张量维里分析

[English](tensor_virial.md) · [可运行示例](../examples/tensor_virial.py) · [推导和文献](adr/0092-tensor-virial.zh-CN.md) · [引力矩](torque.zh-CN.md)

以恒定图样速度旋转的棒，在固定轴上的质量二阶矩仍会变化。稳定气流也会持续把动量带过静止边界。只看标量维里比可能漏掉这些信息。先明确要追踪什么。

| 研究问题 | 测量入口 | 主要诊断 |
| --- | --- | --- |
| 哪些力支撑或压缩某个成分？ | `TensorVirial` 或 `tensor_virial` | 检查 `K`、各源 `W`、主轴和有符号投影。 |
| 这些力能否解释同一批粒子的形变？ | `virial_history` | 在共同坐标轴上比较 `I_ddot/2` 和瞬时方程右端。 |
| 固定物理边界内发生了什么？ | `GasVirial` 或 `eulerian_virial`，再用 `eulerian_history` | 先检查缺项和面积覆盖，再比较导数。 |

## 从单帧开始

下例假设已用 pynbody 载入快照 `sim`，各成分使用共同的物理坐标。现场求粒子引力使用已有原生求解器。给定加速度时，直接用 NumPy 归约。

```python
import numpy as np
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import TensorVirial

stars = FamilyFilter("star") & Sphere("5 kpc")
op = TensorVirial(target=stars, softening="100 pc", check=32)
v = op(sim)
print(v.count, v.mass, v.center, v.frame_velocity)
print(v.sources, v.gravity.source_count, v.gravity.uncovered_sources)
print(v.traces.W, v.projected.K, v.relative_residual)
axes = v.principal.I.directions
along_shape = axes.T @ np.asarray(v.W) @ axes
```

孔径以输入坐标原点为中心。测量参数 `center` 改变力臂，筛选条件和拟合势接收的位置保持不变。先确定坐标系，再应用筛选。`target` 限定受力粒子，外层视图或筛选会同时裁剪引力源。默认将整个活动视图按族分源。可传 `sources={"stars": "star", "halo": "dm"}`，或将名称映射到布尔掩码、筛选器及[拟合势模型](orbits.zh-CN.md)。

受力粒子可以属于源，求解时排除粒子自身。粒子源之间禁止重叠，也会拒绝可识别的重复拟合分量。平滑势通常没有可靠的母粒子 ID。先排除其他源中参与拟合的物质，再用 `independent_sources=True` 明确确认。直接提供多个加速度场时也需要确认独立性。覆盖只针对当前视图。平滑源计数 −1 或覆盖未知均不代表不存在质量。检查 `gravity.errors` 中可选的直接求和抽检结果、软化区间及源与目标的重合数。抽检无法反映截取范围外缺失的引力。

| 结果 | 定义 | 单位 |
| --- | --- | --- |
| `I` | $\sum m\,rr^\mathsf{T}$ | Msol kpc² |
| `I_dot` | 固定各粒子质量时的 $2\,\mathrm{sym}\sum m\,ru^\mathsf{T}$ | Msol kpc km/s |
| `K` | $\tfrac12\sum m\,uu^\mathsf{T}$，含有序运动和随机运动 | Msol (km/s)² |
| `W[s]` | 来自 `sources[s]` 的 $\mathrm{sym}\sum m\,ra_s^\mathsf{T}$ | Msol (km/s)² |
| `W_total`、`residual` | 引力维里张量总和及瞬时方程右端 $R=2K+\sum_s W_s+\sum_j F_j$ | Msol (km/s)² |

取 $\mathrm{sym}(A)=(A+A^\mathsf{T})/2$。张量对称，最后两维为 `(3, 3)`。当各粒子质量固定且所有相关力均已计入时，$R=\ddot I/2$。参考系项 $F_j$ 保存在 `frame_terms`。`relative_residual` 为 $\lVert R\rVert_F$ 除以 $\lVert2K\rVert_F+\sum_s\lVert W_s\rVert_F+\sum_j\lVert F_j\rVert_F$。分母为零返回 NaN。拆分一个引力源可能改变分母，比较时应保持分源方式一致。

`traces`、`principal` 和 `projected` 分别给出迹、主值和主轴、指定方向的二次型。特征值升序排列，方向按列存放，正负号任意。`resolved` 只标识数值舍入尺度上能否分开相邻特征值，近简并时仍需检查采样稳定性。`axis` 默认为 +z，计算时先单位化。各项应投影到同一组轴上，分别排序后的特征值不能直接相加。

`InertiaTensor` 返回经典转动惯量 $\mathrm{tr}(I)\mathbf{1}-I$。完整、孤立、牛顿自引力的成对求和中，`W` 的迹等于自引力势能。软化会改变力的导数关系。截断孔径、单向示踪受力、周期坐标及外场通常也会破坏这一等式。单独研究能量时使用 `SelfBinding`。

[虚功检验](../tests/test_gravity_virial.py)只改变接收粒子的坐标，它们作为引力源的位置也随之变化。固定质量、软化和盒长。对 $x_{ib}\mapsto x_{ib}+t r_{ia}$，总势能 $U=\frac12\sum_i m_i\Phi_i$ 在零点的负导数给出 $B_{ab}=\sum_{i\in R}m_i r_{ia}a_{ib}$。其对称部分为 $W$，例如 $B_{xy}-B_{yx}$ 给出绕 $z$ 轴的引力矩。由此可用直接求和与 Ewald 的势检验这两种归约。默认网格力保持成对反对称性，导数检验会包含有限插值误差。研究固定场中的测点时，还可用[数组求解器](../pynbodyext/gravity/README.zh-CN.md)直接对三次插值势求导。

使用[自适应势](adaptive_potential.zh-CN.md)时，检查 `v.gravity.potential_quality[name]`。`passed` 对应拟合时的测试点与容差。`in_sample_count` 和 `in_sample_mass` 给出当前受力群中落在粗略径向和高度范围内的数量与质量，使用重新定心前的模型坐标。对新力矩结果按 ID 取子集时会重算这些统计。固定拟合和未记录此信息的旧结果没有该条目。即使拟合未达标或有目标超出采样范围，仍保留原始受力张量。时间序列的 `valid` 只表示可做数值对照，所用势的可靠性须另查 `gravity_samples`。

用另一组受力粒子检验拟合场。在相同粒子、中心和力律下，逐源对照直接求和得到的 $W_s$。分别检查迹和无迹部分 $W_s-\mathrm{tr}(W_s)\mathbf{1}/3$。迹的误差很小时，各向异性的误差仍可能很大。参考范数接近零时应报告绝对差。用软化的参考力检验未软化的展开时，差异还包含力律的变化。

## 坐标和外场

采用物理位置 kpc、速度 km/s 和加速度 (km/s)²/kpc。带单位的输入会换算，传给 `tensor_virial` 的裸数组应已经使用这些单位。即使研究旋转系，也要输入真实物理速度。速度缺失不会补零。换算共动长度不会自动把本动速度变成物理间距的时间导数。按模拟约定补齐膨胀项并避免重复计入，加速度也必须对应同一物理运动方程。分析时间序列前先展开周期坐标。分析单帧时，同时选择引力边界和计算力臂的坐标范围。

- 未给盒长时，默认的 `method="tree"`、`"direct"` 和 `"fmm"` 求孤立引力。给出 `box_size` 时，这三种方法要求源和接收粒子共同展开后沿各轴的跨度都小于半个周期。直接求和使用最近镜像。
- 要在完整立方盒中测量局部结构，把接收粒子的掩码传给 `target`，在视图内保留全部源。例如 `TensorVirial(target=mask, method="treepm", box_size=L, center=x0, mesh=128, kernel="spline", softening=h, check=8)`。提供物理盒长和样条完整支撑半径。选择 `x0` 使接收粒子力臂在各轴的跨度均小于半个周期。[严格周期方法](../pynbodyext/gravity/README.zh-CN.md)逐成分重复所选质量，并扣除其平均密度。局部截取仍缺少外部质量。膨胀系统的完整物理运动方程还需要考虑周期引力矩以外的项。
- 检查 `gravity.boundary`、各源的 `gravity.solver_info` 和 `gravity.check_method`。严格周期方法用 Ewald 抽检，也能看到网格误差。`gravity.compact` 记录原有源和接收粒子的整体紧致性。该值为假时，仍可从严格周期力矩归档选出紧致的 ID 子集测量维里张量，力误差抽样仍对应原选择。旧归档可能缺少求解器信息。
- `GasVirial` 要求固定、已展开的物理体积。研究历史时，先展开轨迹并保持物理坐标轴连续。现场和由力矩归约的维里测量均需重算，以使用版本 2 的签名。

| `frame` | 原点和速度 | 附加项 |
| --- | --- | --- |
| `"com"`，默认 | 目标质心和质量加权平均速度，坐标轴保持平行 | 逐源减去质量加权平均加速度。均匀场贡献为零。 |
| `"inertial"` | 指定 `center` 和恒定 `frame_velocity`，默认均为零 | 无 |
| `"translating"` | 另需指定 `frame_acceleration` | 原点加速度只减一次。 |
| `"rotating"` | 指定 `omega`，单位 km/s/kpc，可选 `omega_dot`，单位 (km/s/kpc)² | 采用 $u=v-V-\Omega\times r$，计入平移、科里奥利、离心和欧拉项。 |

`center`、`frame_velocity` 和 `frame_acceleration` 是测量时刻的参考系信息。`gravity.chart_center` 记录初始坐标原点。仅做基变换不会扣除图样转动。在质心系内，若环境加速度为 $a=a_0+Tr$，则 $W=\mathrm{sym}(IT^\mathsf{T})$。加速度梯度 $T$ 的量纲为时间的负二次方。伸展特征方向对应正的引力矩投影。直接使用实际加速度也能保留非线性潮汐。

```python
from pynbodyext.properties import tensor_virial

x = np.array([[-2., 0, 0], [2., 0, 0]])
u = np.array([[0, -1., 0], [0, 1., 0]])
gradient = np.diag([0.2, -0.1, -0.1])
env = tensor_virial(x, u, [1, 1], x @ gradient.T + [4, 5, 6], axis=[1, 0, 0])
np.testing.assert_allclose(env.projected.W_total, 1.6)
```

## 共享一次引力求解

使用 `GravitationalTorque(id_field="iord")`，保存相对于测量中心的位置、质量、速度、ID 和加速度。只有力矩向量时无法恢复对称的引力维里张量。无需保留逐粒子加速度时，`TensorVirial` 会逐源处理。

```python
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.properties import GravitationalTorque, VirialFromTorque, VirialResult

forces = GravitationalTorque(id_field="iord", softening="100 pc")
both = Pipeline({"torque": forces, "virial": VirialFromTorque(source=forces)})
result = both(sim)
bins = Bin1D("r", edges=[0, 2, 5, 10])(sim.star)
parts = [
    VirialResult.from_torque(result["torque"], ids=bins.particles_at_bin[i]["iord"],
                             frame="inertial")
    for i in range(3) if len(bins.particles_at_bin[i])
]
```

`VirialFromTorque` 也接受精确的 `ids`，可以固定查询各成分。比较可加性时须使用相同的原点、速度、坐标轴和力场。各成分单独转到质心系会扣除各自的整体运动，通常不再可加。对目标子集复用求解时，力的抽检仍对应母样本。缺失或重复的 ID、缺失的速度都会报错。不同粒子族若共用同一编号范围，应按命名空间分别追踪或使用全局唯一的存储字段。成员会变化的孔径可直接用目标掩码。

对于大掩码或拟合模型的大型验证数组，签名可能只保存摘要，此时无法通过 `signature_key` 重建输入。对有稳定文件标识的快照，可在打开的[数据库](database.zh-CN.md)中用 `ref = forces.run(sim).save(db)` 保存结果。即使无法重建计算器，也能用 `VirialResult.from_torque(db.fetch(ref).value)` 重新归约。保留原选区，用 `model.save(path)` 另存拟合势。

### 恢复成分之间的相对运动

设某一成分质量为 $M$，其质心相对共同惯性参考系的位置和速度分别为 $d$ 和 $u$。令 $A_s$ 为该成分受到的第 $s$ 个源的质量加权平均加速度（`source_acceleration`）。从各自质心系还原到共同参考系时，先给每个成分的各项加上下列修正，再合并成分。

| $I$ | $\dot I$ | $K$ | $W_s$ |
| --- | --- | --- | --- |
| $M dd^\mathsf{T}$ | $2M\,\mathrm{sym}(du^\mathsf{T})$ | $M uu^\mathsf{T}/2$ | $M\,\mathrm{sym}(dA_s^\mathsf{T})$ |

各轴须平行，受力样本须一致。无量纲残差不可直接相加，应在合并张量后重新计算。[成分检验](../tests/test_virial_gravity.py)还用对称部分和关于同一原点的引力力矩重建完整的 $\sum m ra_s^\mathsf{T}$。

## 时间和成员

```python
from pynbodyext.properties import virial_history

# rows 将快照号映射到带 ID 的测量。缺失的快照用 None 表示。
history = virial_history(rows, times_gyr, max_step_gyr=0.25)
print(history.missing_count, history.extra_count, history.changed_mass_count)
print(history.stencil_size, history.valid, history.relative_residual)
```

用快照号到物理年龄的映射给出 Gyr 时间。也可传入带分支时间轴的 StudyTable 并指定 `label=...`。保存结果的回执和缺帧原因会保留。每条时间轴只用一种产品。`TensorVirial` 需设置 `id_field`。对 `ParticleSample(ids, fields={"mass": "Msol"})` 或已组装的粒子轨迹，以整个查询为参照。没有力场时仍能估计运动学导数。要比较力场，可采样三个带单位的加速度标量列，再按 xyz 顺序传入 `acceleration_fields=(ax, ay, az)`。

- 对带追踪信息的维里或力矩结果，首个实测时刻的 ID 集合定义成员。每个 ID 的质量必须严格恒定，不同粒子之间可以不同。离开孔径、文件缺失、成员替换和质量变化含义各异。仅凭任何一种情况都无法测量边界通量。
- 使用固定惯性轴或平行的质心轴。`basis[i]` 的行表示从共同坐标到测量坐标的变换。时间序列用 $Q^\mathsf{T} I Q$ 把每个张量转回共同坐标。当前现场受力测量若记录到活动变换，就要显式给出基。只有轴未改变时才可用单位阵。已经写入文件、采样或旧结果的变换无法反推。基变换也不能还原移动原点或已扣除图样转动的速度。惯性系原点须按同一恒定速度平移。
- 相邻三个时刻可拟合二次多项式并估计一、二阶导数。有五个有效时刻时使用四次拟合，`I_dot_error` 和 `I_ddot_error` 给出五点与三点结果的逐分量绝对差。同时检查 `condition`、`I_dot_difference` 和 `I_ddot_from_rate`。端点、成员缺失、病态窗口和时间缺口不会被静默填充。按物理时间尺度设置 `max_snapshot_gap` 和 `max_step_gyr`。只有三点时没有误差对照。
- `history.lhs` 是 $\ddot I/2$，`history.rhs` 是瞬时力学预算 $R$。两者之差为 `history.residual`。`history.comparison_scale` 在瞬时分母 `history.scale` 上加 $\lVert\ddot I/2\rVert_F$。`valid` 表示数值比较有数据支持。误差对照反映采样间隔与未解析演化的影响，不能作为置信区间或稳定性阈值。

## 物理空间固定气体体积

在同一静止、已展开的惯性坐标系内固定控制体，参考速度为零。选择体内气体单元，同时保留体外的引力源。体积和边界项使用相同的固定 `center`。即便没有边界，`GasVirial(internal_energy_field="u")(sim)` 也会测量视图内全部气体的体积项。离线的 `eulerian_virial` 接受惯性系 `VirialResult`。直接提供加速度时须确认 `gravity_only=True`。包含压力或磁力的流体总加速度不能作为这里的引力。`eulerian_history` 要求在固定坐标轴下采样，拒绝记录到活动快照变换的序列。

```python
from pynbodyext.properties import GasVirial, eulerian_history, virial_surface

# mesh 是朝外的 triangular_surface。每个网格应覆盖边界两侧。
surface = virial_surface(mesh, velocity_grid, density_grid,
                         pressure=thermal_grid, magnetic_field=magnetic_grid)
gas = GasVirial(target=inside_gas, boundary=surface, pressure_field="pth",
                magnetic_field="B", softening="100 pc")(sim)
print(gas.terms.keys(), gas.missing, gas.volume_ratio)
print(surface.coverage.advection["coverage"])
# gas_rows 记录多个时刻同一固定网格上的测量。
series = eulerian_history(gas_rows, times_gyr)
```

`inside_gas` 可以是整个活动视图中只选气体的掩码或筛选器。用 `VirialSurface(source=inputs)` 接收输出 `surface`、`velocity`、`density`、`pressure` 和 `magnetic_field` 的 Pipeline。沿用[表面输运](gas_dynamics.zh-CN.md)的数据约定，可传带单位的常数、逐面数据或同一坐标系的笛卡尔网格。密度网格默认读取 `density`，其他量读取 `values`，可用 `fields` 自定义。给共享网格在边界两侧留出余量，速度采用质量加权，明确选取压力和磁场权重。插值场的乘积会漏掉未解析尺度的应力关联。

令 $n$ 为外法线。在高斯 cgs 单位下，$\sigma=-P\mathbf{1}+(BB^\mathsf{T}-B^2\mathbf{1}/2)/(4\pi)$，向外的惯性矩通量为 $\Phi=\oint \rho\,rr^\mathsf{T}(v\cdot n)\,dA$。没有质量源汇时，固定体积内的一阶导数等于物质导数减去 $\Phi$。与 $\ddot I/2$ 对照时，在 $2K+W$ 上加入以下带符号的项。

| 各项 | 带符号贡献 |
| --- | --- |
| `pressure_volume`、`magnetic_volume` | $-\int\sigma\,dV$ |
| `pressure_surface`、`magnetic_surface` | $\mathrm{sym}\oint r(\sigma n)^\mathsf{T}\,dA$ |
| `advection` | $-\mathrm{sym}\oint \rho\,rv^\mathsf{T}(v\cdot n)\,dA$ |
| 时间序列中的 `flux_term` | $-\dot\Phi/2$ |
| `feedback` | 额外独立体力的对称维里张量 |

整单元体积为 $m/\rho$，需要存储的正密度 `rho`。热压默认读存储字段 `p`。也可选 `internal_energy_field="u"`，以 $(\gamma-1)\sum m u$ 计算压力积分，默认 $\gamma=5/3$。检查有效状态方程和未解析气相。热压字段不能再包含磁压。裸磁场需要显式的 `magnetic_unit`，宇宙学磁场须先按数据约定换算。只有物理上可忽略磁场时才用 `magnetized=False`。

检查 `missing` 和 `partial_rhs`。提供独立的 `feedback_field` 或显式声明 `no_feedback=True`。只有控制体内部没有气体质量源汇时才可确认 `mass_conserved=True`，允许气体穿越边界。缺面时只积分有效面积，不按比例外推。通量不完整时不做闭合比较。对每个三角面上恒定的质量流，$rr^\mathsf{T}$ 的几何积分精确，物理场仍在面心采样。闭合网格中每个按共边连通的壳层都必须有正的有向体积。报告的总体积直接累加各壳层的体积，与矩的参考原点无关。仍需独立核对自交、嵌套空腔以及目标与网格是否相符。检查 `volume_ratio` 偏离 1 的程度，分别加密体网格和三角面。移动边界或变化的网格需要另行推导输运方程。

在时间序列中查看 `series.count`、`series.mass` 和 `series.boundary_coverage.advection`。也可分别检查 `pressure_surface` 和 `magnetic_surface` 的面积覆盖率。没有测量的覆盖率为 NaN，已采样但完全无效的非空表面返回 0。无内部质量源汇时，控制体内质量仍可因穿越边界而变化。[自由膨胀检验](../tests/test_gas_virial.py)使用 $v=x/(t+t_0)$、$\rho\propto(t+t_0)^{-3}$，此时物质加速度为零，而 $\ddot I/2=6I/(t+t_0)^2$。

## 复现和反证

```shell
uv run --no-sync python examples/tensor_virial.py --output .cache/virial
uv run --no-sync python benchmarks/compare/tensor_virial.py --particles 200000 --repeats 5
uv run --no-sync python benchmarks/compare/tensor_virial.py --particles 10000 --targets 256 --repeats 3
```

请选择新的输出目录。[示例](../examples/tensor_virial.py)写入 PNG 和附单位的 NPZ，检验谐振子场中的旋转棒、恒星与暗晕共用的引力求解，以及穿过四面体的均匀加速气流。最后一例中的 $I$ 恒定，非零体力项恰好被通量导数抵消。[性能脚本](../benchmarks/compare/tensor_virial.py)独立检查外积求和与线性潮汐恒等式，也可测量求解引力和复用已有力场的开销。

对模拟样本分别改变目标孔径、引力源范围、软化长度和求解精度。将固定成员与孔径选样对照，使用更密的快照，并分别改变体积和表面分辨率。[线性压力梯度](../tests/test_gas_virial.py)可检查空间收敛，[旋转棒和缺帧测试](../tests/test_virial_history.py)检验时间分辨率。报告无量纲残差时，同时给出已测项、未计入的物理过程及其敏感性。
