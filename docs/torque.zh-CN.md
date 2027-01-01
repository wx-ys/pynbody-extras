# 角动量去了哪里？

[English](torque.md) · [可运行示例](../examples/torque_budget.py) · [测量索引](../pynbodyext/properties/README.zh-CN.md) · [方法和参考文献](adr/0075-angular-momentum.zh-CN.md)

先明确测量对象。5 kpc 内气体所受的某项力矩为负，说明在**这个时刻**该力使气体沿
指定轴的角动量减少。下一时刻区域内的角动量还取决于哪些物质进入、离开或改变质量。
实测变化甚至可能与瞬时力矩符号相反。

| 问题 | 测量入口 | 先检查什么 |
| --- | --- | --- |
| 哪些源对这批粒子施力？ | `GravitationalTorque` | 用直接求和抽检加速度和力矩。 |
| 哪些组之间在交换角动量？ | `TorqueMatrix` | 检查成员、对角项和双向互易偏差。 |
| 同一批对象如何变化？ | `angular_momentum_budget` | 检查 ID 覆盖率、采样间隔和质量变化。 |
| 一个区域内发生了什么变化？ | `mode="eulerian"` | 选择端点成员变化或独立测量的表面通量。 |

## 测量选区所受力矩

快照 `sim` 的 `pos` 和 `mass` 需有可换算的物理单位。下例假设已平移到星系中心，
盘面法向为 +z，包含 `star`、`gas`、`dm` 和 `bh` 粒子族，且已知 Plummer 软化长度。
实际分析要改用数据对应的软化参数。粒子引力需要[原生扩展](../README.zh-CN.md#安装)。

```python
import numpy as np
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import GravitationalTorque, TorqueMap, TorqueProfile

inner_gas = FamilyFilter("gas") & Sphere("5 kpc")
sources = {"stars": "star", "gas": "gas", "halo": "dm", "central": "bh"}
lengths = {"star": "100 pc", "gas": "80 pc", "dm": "250 pc", "bh": "100 pc"}
measure = GravitationalTorque(
    sources, target=inner_gas, axis=(0, 0, 1), softening=lengths,
    method="tree", theta=0.5, check=256,
)
edges = np.linspace(-5, 5, 101)
recipe = Pipeline({
    "particles": measure,
    "rings": TorqueProfile(np.linspace(0, 5, 21), source=measure),
    "map": TorqueMap(edges, edges, source=measure),
})
result = recipe.run(sim)
t = result.value["particles"]
k = t.sources.index("stars")
print(t.total[k], t.total_projected[k], t.overlap[k])
print(t.errors["stars"].torque.relative_rms)
```

省略 `sources` 会自动按当前视图中的粒子族拆分。传入 `["star", "dm"]` 这样的序列
可指定顺序。带标签的源和目标可以是 `"all"`、粒子族名称、与当前视图等长的布尔掩码
或筛选器。源还可以是[势模型](orbits.zh-CN.md)。已知但没有粒子的族贡献为零。
未知粒子族名称会报错。

`target=` 只限接受作用的粒子。计算器外层的 `.filter(...)` 会**同时限制源和目标**。
将坐标变换施加在整个计算上，使各组共享同一套坐标。`center=` 用 kpc 指定力矩原点，
不会平移筛选器或势模型。请在输入坐标中设置筛选中心。跨快照测量时，先在公共惯性
基底下获取数据，再应用下文的时变参考系。

### 读取带符号的量

对源 s 和目标 i，力臂为 **r**ᵢ = **x**ᵢ − **C**。比力矩为 **r**ᵢ × **a**ᵢₛ，
乘以目标质量 mᵢ 得到力矩。与归一化的 `axis` 点乘得到带符号的轴向分量，
正值代表沿该轴增加。反转轴向会反转符号。

| 字段 | 形状 | 物理单位 |
| --- | --- | --- |
| `acceleration` | (源, 目标, 3) | (km/s)²/kpc |
| `specific`、`specific_projected` | (源, 目标, 3)、(源, 目标) | (km/s)² |
| `torque`、`projected` | 同上 | Msol (km/s)² |
| `total`、`total_projected` | (源, 3)、(源,) | Msol (km/s)² |

`indices` 是当前视图内的行号。零质量示踪粒子可以有非零加速度，所受总力矩为零。
结果已脱离输入快照。之后可用 `t.profile(edges, geometry="spherical")` 或
`t.map(x_edges, y_edges, north=...)` 重新分箱，无须重算引力。默认剖面采用绕
`axis` 的柱半径。最后一个分箱包含右边界。查看 `excluded` 了解有多少粒子落在范围外。

每格的力矩是**矢量和**，比力矩是该和除以格内目标总质量。不能直接将各格的比力矩
相加。空格或总质量为零的格子没有定义比力矩。图像行沿投影北向，列沿北向 × 参考轴。
矢量分量仍在原始 xyz 基底下。二维图每个像素存的是总量，需要面密度时再除以
该像素的物理面积。

```python
from pynbodyext.imaging.image import ImageData

sky = result.value["map"]
image = ImageData(sky.specific_projected[k], x_edges=sky.x_edges, y_edges=sky.y_edges)
rings = result.value["rings"]
np.testing.assert_allclose(rings.mass.sum(), t.mass.sum())
```

### 选择求力方法

- `softening=0` 使用牛顿引力。固定软化长度可用标量、单位字符串、字段名、按当前行
  排列的数组、计算器或粒子族到长度的映射指定。映射须覆盖每个在场的粒子族。
  每对粒子取 max(hᵢ, hⱼ)。Plummer 加速度分母为 (d² + h²)³ᐟ²。
  `kernel="spline"` 要求输入**完整支撑半径**，超过 h 后恢复牛顿引力。不能直接代入
  定义不同的平滑长度。自适应软化修正和长程网格引力需要额外信息。
- 同一快照内按行匹配，与跨时间追踪的 ID 无关。树算法也只排除粒子自身。位置重合
  的不同粒子需要正的配对软化。重复引用同一祖先行会报错。源和目标可以相互重叠。
  在源目录或目标目录内部，默认禁止组间重叠。`allow_overlap=True` 会报告重复入组的行数。
  此时不要对重叠组的行或列求和。
- `method="direct"` 遍历所有源与目标粒子对。默认树参数为 `theta=0.5`、
  `leaf_capacity=8` 和 `multipole_order=3`。开角为零时完全展开到叶节点。
  阶数限制原生展开所用的导数阶数。取 3 时加速度包含四极项，取 2 时绕质心
  展开的加速度只有单极项。
  如果目标在三个坐标轴上距节点几何中心都不超过节点边长的 0.6 倍，
  树也会展开该节点。为保护此范围之外的近邻，边长和绕质心的源包围半径上界
  都须小于 min(θ, 1) 乘目标到质心的距离。
  对样条核，节点的最近侧也必须在支撑半径之外。Plummer 展开保留共同的配对软化
  长度。混合长度按长度平方上下限的中点展开，加入质量加权修正，从 2 阶起还
  计入与位置有关的项。接受节点前同时检查离散范围、目标长度下限及空间尺度。
  θ 低于 0.5 时，继续减小 θ 也会收紧这一判据。长度差异大、目标少时，直接求和
  有可能更快。误差界与适用范围见 [ADR-075](adr/0075-angular-momentum.zh-CN.md)。
  请改变这些参数和源选区大小做收敛检验。很小的加速度误差也可能主导产生力矩的
  切向分量。`check=N` 用种子零无放回抽取至多 N 个目标，`check_indices` 记录当前视图
  行号。`errors[name]` 保留逐目标的绝对误差、相对误差、均方根误差以及整个样本的
  矢量范数之比。参考值为零时相对误差未定义。
  例如，将一组近似对称的 4,096 对源粒子整体旋转十二次。θ = 0.5 时，加速度相对
  误差中位数为 0.020%，比力矩则为 85%。θ = 0.25 时比力矩误差降至 4%。这些数值
  依赖具体样本。测量弱信号时，请用直接求和检查力矩本身，并减小 θ 后复算。
  如果各项之间存在大幅抵消，还应对相同选区的有符号总力矩做对照。
- 指定物理盒长 `box_size` 后，力臂取相对原点的最近镜像。孤立的 `tree` 与 `fmm`
  要求共同展开后的各轴跨度都小于半个立方盒长。更宽的选区可以用 `direct` 逐对
  取最近镜像。恰好相距半盒时镜像由约定决定，配对位移可能不同于两个力臂之差。
- 改变 `center` 时保持引力场固定。周期求解器及参照解均沿用快照坐标轴和原始物理
  位置，力臂会变化并可能切换镜像，网格相位保持不变。指定盒长后，紧致选区的孤立树
  以所选行中的首行为基准展开坐标。两项引力矩测量的签名版本均为 2，旧测量需重算。
- 计算完整周期引力可选 `ewald`、`tree_ewald`、`fmm_ewald`、`pm`、`p3m`、`treepm`
  或 `fmmpm`，均需显式传入 `box_size`。即使选区很紧致，仍计入全部镜像。选区只代表
  该周期成分，局部样本缺少母盒中的其余物质。网格方法可调 `mesh`、`assignment` 和
  `interlace`，分裂核可调 `split_scale`。纯 PM 要求粒子软化为零，使用网格分裂的
  Plummer 核要求源长度统一。参见[引力契约](../pynbodyext/gravity/README.zh-CN.md)。
- 核对 `boundary` 和各源的 `solver_info`。设置 `check=N` 时，周期方法的
  `check_method` 为 Ewald，其余为直接求和。纯 PM 的误差包括网格赋值场与点质量解
  之间的偏差。大样本的参考检查成本可能很高。
- 已跟踪速度时，[张量维里分析](tensor_virial.zh-CN.md)可以复用紧致接收粒子组上的引力。
  严格周期方法允许其余源分布在整个盒内，力的诊断仍对应原有选区。

平滑势对照需要在已展开并定心的坐标中拟合。模型直接读取输入坐标，其自身的平滑和截断
决定引力场。下例在相同目标行上做比较。

```python
from pynbodyext.properties import PotentialExpansion

fit = PotentialExpansion(scale_radius=5, nmax=8, lmax=4).filter(FamilyFilter("dm"))
smooth = GravitationalTorque({"halo": fit}, target=inner_gas)(sim)
direct = GravitationalTorque(
    {"halo": "dm"}, target=inner_gas, method="direct", softening=lengths,
)(sim)
print(smooth.compare(direct)["halo"].torque.relative_rms)
```

也可传入独立的 `PotentialModel`。拟合质量已知，但无法从系数恢复成员行，粒子数和
重叠数记为 −1，无法逐粒子排除自作用。在目标群上拟合的场可能包含目标自身的密度。
不要把同一批物质既作为平滑场又作为粒子源相加。如需重放配方，可使用势拟合计算器。
大掩码或直接传入的系数数组可能需要单独保存结果或模型。

## 检查交换，不预设抵消

```python
from pynbodyext.properties import TorqueMatrix

disc = FamilyFilter("star")
central = Sphere("3 kpc")
groups = {"inner": disc & central, "outer": disc & ~central, "rest": ~disc}
exchange = TorqueMatrix(groups, method="direct", softening=lengths)(sim)
print(exchange.targets, exchange.sources)
print(exchange.projected[0, 1], exchange.projected[1, 0])
print(exchange.complete, exchange.conservation_expected, exchange.relative_defect)
```

直接求和适合规模可控的选区。矩阵对每个源在目标并集上求力一次，逐列汇总。
粒子工作内存取决于选区和树，不构造逐粒子的两两作用矩阵。矩形比较或平滑场要显式
传入 `targets={...}`。第 i 行接收第 j 列的作用。各项共用一个原点，将原点平移 d 后
力矩改变 −d × **F**。

当两侧成员一致时，`reciprocal_rows` 按成员匹配每个源对应的目标行，即使排列不同也能
检查。对齐后的力矩偏差为 Dᵢⱼ = Tᵢⱼ + Tⱼᵢ，对角项是自力矩的两倍。`force_defect` 是
对应的双向力之和。`relative_defect` 将 |Dᵢⱼ| 除以两个方向上逐目标力矩模长的总和。
分母为零时返回 NaN。无法匹配的目录返回 `None` 表示无互易诊断。

`complete` 表示源和目标各自恰好覆盖当前视图一次。`conservation_expected` 还要求
成员匹配、在同一紧致展开中计算，并采用直接求和或完全展开树的中心力。反对称性来自每对
粒子都有 (**r**ᵢ − **r**ⱼ) × **F**ᵢⱼ = 0。单向树遍历可能破坏该关系。周期力通常
不是中心力，此时 `conservation_expected=False`。FMM 对称遍历的线动量守恒也
不能保证任意组间的角动量收支平衡。解释微弱交换前请对照相同边界的参考解。截取范围内的完整性不能排除外部潮汐。

## 核算一个时间区间

指定 `id_field="iord"` 可记录精确的整数 ID 和输入速度。ID 字段可以只存在于目标
粒子族中。请使用同一个稳定的 ID 命名空间。数值单元细化、质量交换或成星之后，
同一 ID 未必还代表同一团气体。

下例从[解析示例](../examples/torque_budget.py)取两个时刻，使用物理时间。
示例提供的角频率单位为 km/s/kpc。

```python
from pynbody.array import SimArray
from examples.torque_budget import EPS, OMEGA, binary
from pynbodyext.properties import angular_momentum_budget

phases = [0.0, np.pi / 2]
times = SimArray(np.asarray(phases) / OMEGA, "kpc s km^-1")
star = GravitationalTorque("dm", target="star", id_field="iord",
                           method="direct", softening=EPS)
frames = [star(binary(phase)) for phase in phases]
budget = angular_momentum_budget(frames, times, ids=[101])
print(budget.delta, budget.terms["gravity"], budget.residual)
print(budget.valid, budget.coverage, budget.gravity_samples)
```

无单位的时间按 Myr 解释。每个时刻都要有严格递增的时间，包括显式缺测时刻。
快照映射按快照号排序，序列按位置编号。快照编号不连续不会自动插入缺测，请用
`None` 标明缺失测量。对于已脱离数据库的分支表，用
`angular_momentum_budget(table, times, label="torques")`。还可由
`flux_label="surface"` 读取同一时间轴上的表面通量列。查看 `reasons`、
`receipts`、`surface_reasons` 和 `surface_receipts` 了解缺测原因与来源。

也可使用已有的 `ParticleSample(..., fields={"mass": "Msol"})` 结果和
`particle_trajectories`。请保留默认的 `include_velocity=True`。仅含位置的[暗晕轨迹](splashback.zh-CN.md)
缺少计算角动量所需的速度。直接输入轨迹和传入样本映射时都会因此抛出 `ValueError`。
实测零速度仍然有效。手动组装轨迹时，快照号须严格递增，每帧保留一个状态和一个引用
（适用时可填 `None`）。粒子存在标记必须是无缺失值的布尔数组。粒子未出现时标为
`False`，缺帧仍保留在时间轴上。受力项需另行提供。
基于轨迹的区域只覆盖原始查询的 ID。请保证查询集完整，或在每个时刻测量整个区域。

### 决定统计哪些物质

- **固定粒子群**（默认）。传入 `ids=`，或使用原始轨迹查询集或第一个可用力矩样本。
  每个目标 ID 都必须在区间两端出现。`coverage` 给出找回的比例。仍可查看部分成员
  的存量，但对应区间的预测量和残差未定义。
- **按端点成员统计区域**。设 `mode="eulerian"`，在每个时刻独立选取空间区域。
  新增成员带入其末时刻的 L，离开成员带走其初时刻的 L。引力与参考系项只计共同成员。
  外部速率与冲量也要针对这批成员。`entered` 和 `exited` 可能包含形成、删除或选区
  改变。两个端点无法确定穿越时刻，也不能发现所有离开后又返回的粒子。
- **控制体积**。在 Eulerian 模式提供 `fluxes={snapshot: flux, ...}` 或已带符号的
  `impulses["boundary"]`。引力和其他速率按各端点的整个区域积分。独立的输运测量
  取代端点成员变化。`membership` 和 `mass_change` 仅作诊断。若另有独立的体积
  质量源项，可传入 `torques["mass"]` 或 `impulses["mass"]`，避免对流入的质量重复记账。

按快照号递增顺序传入通量序列时，缺测位置填写 `None`。即使所有曲面数据均缺失，
也保留观测存量和成员变化。除非提供已记录的边界冲量，否则边界输运保持未知，
不会自动改用端点成员变化。

除独立通量的控制体积约定外，对共同成员使用
Δ(m **j**) = m̄ Δ**j** + Δm **j̄**。质量项是逐粒子计算的第二项。
这一有限差分恒等式不能确定输出间得到或失去的物质携带了多少动量。
可用已记录的质量项替换这一估计。所有计入的贡献均为广延量。

### 区分快照速率与逐步记录

`torques` 接收带名称、单位为力矩、形状为 (N, 3) 的总速率，按真实时间间隔梯形积分。
`impulses` 接收形状为 (N−1, 3)、单位为角动量的已积分量。所有输入均相对移动原点，
用公共惯性基底表示。每个通道只计入一次。已记录的贡献会**替换**同名估计。
用 `"gravity"` 表示全部引力分量的和。`gravity_by_source` 保留各源的快照积分估计，
`quadrature` 保留各通道的积分估计。只有独立测得的力才另取 `"feedback"` 等名称。

受力通道也能传入逐次速度冲量日志。每次更新都要提供物理时间、当时的质量、相对当时
原点的力臂，以及该力引起的速度增量。允许重复 ID。下例中，质量为 2 Msol 的粒子
在两次 1 km/s 的速度更新中沿 +z 共得到 4 Msol kpc km/s 的角动量。
这个独立例子只用于说明日志格式，与上述双体系统无关。

```python
kicks = {
    "time": SimArray([0.25, 1.0], "Myr"),
    "ids": [101, 101],
    "mass": SimArray([2.0, 2.0], "Msol"),
    "lever": SimArray([[1., 0, 0], [1., 0, 0]], "kpc"),
    "delta_velocity": SimArray([[0., 1., 0], [0., 1., 0]], "km s^-1"),
    "complete": [True],
}
# 对应观测时刻为 0 和 1 Myr 时，传入 impulses={"feedback": kicks}。
```

在 (t₀, t₁] 内对 m **r** × Δ**v** 求和，假定输出已包含同时间戳的更新。两端须使用
相同的时间约定。区间边界按事件时钟比较，不加容差。若有紧邻边界的更新，
建议把两个时间数组都用相同的单位和精度记录。独立通量的控制体积要把 `ids`
换成逐次判断的布尔列 `inside`。
其他情况下，按两端共同存在的 ID 筛选日志。已知完整性时请传入标量或逐区间布尔
标记 `complete`。False 使区间无效。空区间只有显式标为完整时才视为零。没有标记的
非空日志可以求和，但完整性未经验证。查看 `kick_coverage` 核实记录情况。
普通快照的速度差不能分离各力的贡献。

### 指定参考系

使用连续的物理位置、速度、时间与坐标轴。跨快照比较前请转换宇宙学速度约定。
仅做长度单位换算不会自动加入哈勃速度。各时刻独立定心或旋转快照可能抹去参考系历史。

1. 设 **C** 为 `center`，**U** 为 `frame_velocity`，**r** = **x** − **C**，
   **u** = **v** − **U**，**L** = Σ m **r** × **u**。两个参考系参数相互独立。
   对轨迹，两者均默认为零。力矩测量结果已指定 **C**。
2. 平移项估计为 −**R** × Δ**U** − (Δ**C** − Δt **Ū**) × **P**。
   对共同成员取 **R** = Σ m̄ **r̄** 和 **P** = Σ m̄ **ū**。完整控制体积则分别对
   两端的 Σ m **r** 和 Σ m **u** 取平均。查看 `displacement_error` 排查未分辨的
   运动或不一致的参考速度。
3. `basis` 为行向量组成的右手正交归一基底 Q。报告的存量是
   Q **L** − Q Σ m **r** × (**Ω** × **r**)，`omega` 以输入基底表示。角速度为零时，
   只在所选基底中表示物理速度。测量共转速度时，需自行提供相容的 Q 和 Ω。
   区间贡献统一用末端基底表示。旋转项包含 ΔQ **L**₀ 和上述负号共转修正的端点差。
   已按端点做了坐标变换，无需额外加入惯性力项。
4. 周期轨迹可用 `box_size` 给出固定或逐时刻的 kpc 盒长。力矩样本自带周期。
   传入连续的 `center` 路径时，须与记录原点相差整数个盒长。检查 `center_jumps`
   和 `image_jumps`。中心或匹配力臂的任意分量在盒长归一化后变化达到半盒，
   区间就会无效。仍可能需要更密的采样或预先展开的坐标。
   在计算通量前，围绕曲面自身的中心一起展开曲面和采样点。曲面中心和粒子参考
   原点须在周期意义下一致。

### 测量输运与应力

```python
from pynbodyext.properties import angular_momentum_flux, triangular_surface

mesh = triangular_surface(
    [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3]],
    [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
)
flux = angular_momentum_flux(
    mesh, SimArray([1., 2., 3.], "km s^-1"), SimArray(2., "Msol kpc^-3"),
    pressure=SimArray(3., "Msol km^2 s^-2 kpc^-3"),
    magnetic_field=SimArray([2e-6, 0., 1e-6], "g^1/2 cm^-1/2 s^-1"),
)
assert flux["closed"] and flux["outward"]
```

可以使用带单位的常量、面采样值或网格。`AngularMomentumFlux` 后处理器接收包含
`surface`、`velocity` 和 `density` 的流水线，还可提供 `pressure`、
`magnetic_field` 和 `surface_velocity`。原有 `surface_transport` 也可提供
参考速度为零时的对流输运。旧结果若未保存原点，预算假定原点为零。原点不同须重新测量。

设外法向为 **n**，面积为 A，边界速度为 **w**。每单位时间流出的角动量为
Σ ρ A [(**v** − **w**) · **n**] (**r** × **u**)。
预算减去该净流出率，同时加上应力矩 Σ A **r** × **t**。
各向同性气体压力的面力为 **t** = −P **n**，高斯单位制磁应力的面力为
[**B** (**B** · **n**) − |**B**|² **n**/2] / (4π)。P 不应包含磁压。
移动边界的速度 **w** 需独立指定，它不决定所携角动量中的速度。

面心采样给出连续通量的估计。平均速度场不包含未分辨的速度相关项。
通过 `surface_coverage` 检查各场的有效面积。只有部分面积有数据时仅累计该部分，
不按覆盖率放大。完全无覆盖时该项未知。`surface_verified` 检查有向边配对，并逐一检查
按共边连通的壳层是否有正的有向体积。一个朝内的壳层就会使检查失败。开放曲面或旧式输运记录无法
证明预算边界闭合。还需独立检查体积选区、各分量朝向、空腔和网格分辨率。

### 用平移体积验证通量符号

上面的四面体体积为 1 kpc³。让密度为 2 Msol/kpc³ 的均匀流充满空间，四面体沿
x 轴平移 1 kpc。角动量原点固定。由于被积函数对位置呈线性，在体心放置一个质量为
2 Msol 的样本即可精确计算存量，两个端点赋予不同的 ID。均匀压强的净力矩为零。
角动量变化的精确值为 2 Δ**x** × **v** = (0, −6, 4) Msol kpc km/s。
如果再次计入成员变化，预测值就会翻倍。

```python
import pynbody
from pynbodyext.properties import ParticleSample

sample = ParticleSample([1, 2], fields={"mass": "Msol"})
velocity = SimArray([1., 2., 3.], "km s^-1")
moving = SimArray([1., 0., 0.], "km s^-1")
states, surfaces = [], []
for i in (0, 1):
    vertices = np.asarray(mesh["vertices"]) + [i, 0, 0]
    patch = triangular_surface(vertices, mesh["faces"])
    state = pynbody.new(gas=1)
    state["pos"] = SimArray([vertices.mean(axis=0)], "kpc")
    state["vel"] = SimArray([np.asarray(velocity)], "km s^-1")
    state["mass"] = SimArray([2.], "Msol")
    state["iord"] = np.array([i + 1])
    states.append(sample(state))
    surfaces.append(angular_momentum_flux(
        patch, velocity, SimArray(2., "Msol kpc^-3"),
        surface_velocity=moving, pressure=SimArray(3., "Msol km^2 s^-2 kpc^-3"),
    ))

region = angular_momentum_budget(
    states, SimArray([0., 1.], "kpc s km^-1"), mode="eulerian", fluxes=surfaces,
)
np.testing.assert_allclose(region.terms["boundary"], [[0., -6., 4.]], atol=1e-12)
np.testing.assert_allclose(region.residual, 0, atol=1e-12)
assert region.valid.all() and region.surface_verified.all()
```

## 解读残差

将 `delta` 与 `terms` 各项之和 `predicted` 比较。未归因的 `residual` 是前者减后者。
无量纲的 `relative_residual` 为残差模长除以 |Δ**L**| + Σ |各项|。分母为零时返回
NaN。`valid` 只说明在当前约定下输入可用。即使为真也应检查覆盖度和求力误差。
`budget.cumulative()` 在首个无效区间停止累加。可用 `start=` 指定后续起始时刻的索引。

运行 `uv run --no-sync python examples/torque_budget.py --output .cache/torque-demo`
生成带符号的二维图、圆环剖面和时间采样检验。示例将圆轨道双体系统和力矩的解析积分
比较。四分之一圈只用一个区间，角动量变化低估 21.46%，改用八个等长区间则低估
0.321%。这里的百分比仅用 |Δ**L**| 作分母。真实粒子样本和适用范围见
[验证记录](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0085/zh-CN.md)。反馈、流体应力、采样误差和选区外的源
都可能影响未闭合量，无法单靠残差分别确定它们的贡献。
