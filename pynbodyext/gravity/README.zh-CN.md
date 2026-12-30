# 粒子引力

[English](README.md) · [包结构](../README.zh-CN.md) · [维护说明](AGENTS.zh-CN.md) · [可运行示例](../../examples/gravity_solvers.py)

## 从快照开始

按照[安装指南](../../README.zh-CN.md#安装)构建可选原生扩展。若导入时出现
`NativeExtensionWarning`，请检查 `GRAVITY_NATIVE_AVAILABLE`。

```python
from pynbody.array import SimArray
from pynbodyext.gravity import calculate_acceleration, calculate_gravity, calculate_potential, prepare_gravity

phi = calculate_potential(sim)
acc = calculate_acceleration(sim, method="direct")
field = prepare_gravity(sim, method="fmm", multipole_order=5, theta=0.45)
points = SimArray([[0.5, 0, 0], [2, 0, 0]], "kpc")
r = field.evaluate(points, quantities=("potential", "acceleration", "tidal"))
print(r.acceleration.units, r.diagnostics["m2l"])
```

一次查询可直接调用 `calculate_gravity(sim, points, method=...)`，默认同时返回势和
加速度。`quantities="tidal"` 单独请求潮汐张量，定义为加速度的雅可比矩阵
$T_{ij}=\partial a_i/\partial x_j$，最后两轴对称。未请求的 `GravityResult` 成员为 `None`。

快照接口返回物理单位的 SimArray，势、加速度、潮汐张量分别为 km²/s²、km/s² 和 s⁻²。
无单位的长度按源位置单位解释。带单位的目标坐标、软化、盒长、网格原点、分裂长度、
截断半径及细化区尺寸使用源快照的上下文换算。标量长度可以使用单位字符串，
如在指定软化核后使用 `softening="50 pc"`。以 kpc a/h 表示的共动坐标 $x$
对应物理长度 $x a/h$ kpc。接口包含 $G$ 和相应的尺度因子幂次，不加入哈勃流或
宇宙学积分项。诊断中的 `mean_density` 和误差界等仍按源数值单位报告。

`prepare_gravity` 复制源并固定历元和单位系统，结果与原快照脱离。单次查询可以
借用输入数组，返回与快照关联的结果。调用结束前请保持借用数据不变。源分布或
目标参考系改变后，重新在相应坐标系准备场。

## 先确定物理问题

| 方法 | 边界 | 主要用途 |
|---|---|---|
| `tree`（默认） | 孤立 | 在缓存的 Barnes–Hut 树上计算粒子或少量测点 |
| `direct` | 无盒长时孤立 | 小样本参考与精确成对力核 |
| `direct` 配合 `box_size=L` | 最近镜像 | 每个源只用一个位移，不含其余镜像及背景 |
| `fmm` | 孤立 | 双树的单元间相互作用和局部展开，适用于大量目标 |
| `ewald` | 周期 | 实空间镜像与共轭傅里叶模的独立参考求和 |
| `tree_ewald`、`fmm_ewald` | 周期 | 屏蔽树或 FMM，与无网格的倒空间求和配合 |
| `pm` | 默认周期 | 网格分辨率下的场，另有孤立卷积选项 |
| `p3m`、`treepm`、`fmmpm` | 周期 | 共用长程网格，短程分别用链表近邻、树或多极展开 |

每种周期解都需要**立方盒**的边长 `box_size`。传入盒长表示将给出的分布做周期延拓。
要解释完整的宇宙学模拟总场，必须覆盖整个母盒并包括全部引力源。局部样本的周期
延拓会重复该样本，无法还原缺失的外部物质。也可有意保留覆盖全盒的某一成分，再
线性叠加各场。网格、原点、滤波和单位须一致，排除自项时各成分使用自己的局部行号。

对于非零模式，周期点质量解满足 $\Phi_k=-4\pi G\rho_k/k^2$。求解扣除均值的
密度场，取 $\Phi_0=0$ 和 $\mathbf{a}=-\nabla\Phi$。一个单位点质量的正规自势为
$+2.837297479480619 G/L$。匹配粒子只去掉中心相互作用，保留有限修正及全部镜像。
参考解也包含软化格林函数的均值修正。孤立势在无穷远为零。不能直接用周期势的零点
判断孤立系统的逃逸能量。

## 使用数值数组和固定场

```python
import numpy as np
from pynbodyext.gravity import Gravity, KernelKind

rng = np.random.default_rng(31)
x = rng.random((4096, 3))
m = np.full(len(x), 1 / len(x))
h = np.linspace(0.001, 0.004, len(x))
g = Gravity(x, m, h, KernelKind.Spline)
probes = rng.random((32, 3))
ref = g.solve(probes, method="ewald", box_size=1, tolerance=1e-13)
solver = g.prepare("treepm", box_size=1, mesh=64, assignment="pcs",
                   theta=0.45, multipole_order=5, threads=4)
value = solver.evaluate(probes)
rows = np.array([12, 0, 12])
subset = solver.evaluate(x[rows], source_indices=rows, target_softening=h[rows])
print(np.linalg.norm(value.acceleration - ref.acceleration) / np.linalg.norm(ref.acceleration))
```

`Gravity` 对源取独立副本。所有数值输入须使用一致的单位，取 $G=1$。构造后请保持
求解器自己的数组不变。一次查询用 `solve`，多批目标复用同一个准备好的场。默认树
仍按需构建，单次覆盖选项不会改变其配置。原有 `direct_*` 和 `tree_*` 方法继续可用。
见[数组所有权](../../docs/adr/0038-native-array-ownership.md)。

- 省略位置时，对所有源粒子求值，使用各自的软化长度并排除自作用。显式传入
  `(M, 3)` 坐标表示外部测点，即使它与源重合。
- `source_indices` 中的 −1 表示外部点。其余行号对应的源必须与目标在原坐标系中
  完全重合。匹配只选择要排除的中心项。需要目标软化时请另传 `target_softening`，
  两个数组都与目标逐行对应。
- 成对长度为 $h=\max(h_s,h_t)$。`KernelKind.Spline` 用完整支撑半径，
  `KernelKind.Plummer` 用 $1/\sqrt{r^2+h^2}$。提供长度时要明确核类型。
  两个不同的未软化粒子重合时，有质量的源产生发散的势和未定义的力。零质量源
  不贡献场。周期粒子核保留跨盒面相减的舍入余量。如果输入时坐标已经舍入到同一点，
  就无法还原它们的间距。检查近邻时请保留原始坐标。

## 选择精度参数

### 直接求和与 Ewald

在 `direct` 或 `ewald` 上设置 `summation="compensated"`，可核对强烈抵消后留下的
微弱净力。后者对每个粒子对的位移求傅里叶相位，$K$ 个共轭模式对的成本为
$O(N M K)$。标准 Ewald 复用结构因子。两种方式都支持所选核内不同的样条或
Plummer 长度。`tolerance`（默认 $10^{-12}$）与 `split_scale`（默认 $L/12$）
共同控制实空间和倒空间截断。请独立改变二者检查收敛。尾项容差无法保证净力
接近零处的相对误差，那里应查绝对误差。采用样条核时，实空间求和还要覆盖成对支撑
范围。`result.diagnostics["real_cutoff"]` 返回本次所有分块实际采用的最大半径，
后续查询仍可缩小。

### 树与多极展开

`tree` 可调非负 `theta`（默认 0.7，最大 1）、`leaf_capacity`（8）与
`multipole_order`（3）。同时请求势和力时只遍历一次树，粒子配对因子及逐个目标的
累加次序与分别调用时相同。0 阶和 1 阶用单极。原有遍历在目标沿各轴距几何中心
不超过 0.6 倍边长时展开节点，并取边长与源包围半径的较大者做开角检验。
Plummer 计算保留软化长度以及混合长度的质量加权修正。默认阶数包含软化长度与
位置的相关项。若离散程度或与空间尺度的耦合过大，继续展开节点。
解析潮汐遍历遇到不同的 Plummer
配对长度会展开节点。有限开角下，截断的各观测量不一定严格互为导数。
见 [ADR-075](../../docs/adr/0075-angular-momentum.zh-CN.md)。

屏蔽树与 FMM 使用 2 至 5 阶，遇到截断、渐消和软化核分段会展开节点。FMM 平移
总次数截断的局部多项式。力和潮汐最高分别为 $p-1$ 与 $p-2$ 次。对非空的全体
源不分块求值时，双向使用对称接受准则。在孤立情形，总线动量守恒到舍入误差。
任意目标和分块自查询会逐批构造接收树，没有此保证。改变分批方式或增减测点
会移动局部展开中心，有限开角下的截断误差也会变化。检验平移时请保留相同的
目标批次。对外部目标可用 `block_size=1` 固定每个测点的展开中心，代价是更多调用。
二阶导数损失两阶展开精度，需单独核对潮汐误差。可查 `symmetric_walk`、
`p2p`、`m2l`、`l2l` 和 `l2p`，单向展开则记录 `m2p`。

外部测点稀疏时，`fmm`、`fmm_ewald` 和 `fmmpm` 可试用 `target_leaf_capacity=1`
或 `2`。该参数仅影响单独构造的接收树，默认沿用 `leaf_capacity`。结果诊断给出
实际容量，全体源不分块求值时始终使用源树容量。较小的叶节点可以减少直接配对，
也可能增加平移次数并改变误差。父节点仍共享局部多项式。请用同一批测点对照参考解。

对孤立 `fmm` 设置正的 `rtol` 或 `atol`，可在几何条件外增加误差检验。默认
`error_policy="local"` 用预估的力尺度逐次检验相互作用。保守的
`error_policy="bounded"` 将误差预算分给互不重叠的源节点，再用真实加速度的
下界复核。成本可能接近直接求和。`max_acceleration_bound` 只覆盖加速度的
泰勒截断，不包含浮点误差、势和潮汐。无单位的 `atol` 以 $G$ 乘源质量单位再除以
源长度单位的平方为单位。快照接口也接受标量加速度 SimArray。

### 网格与分裂方法

- `mesh=64` 表示每边的网格数，`assignment` 支持 `ngp`、`cic`、`tsc`（默认）和
  `pcs`。沉积和采样使用相同权重，为匹配行扣除依赖网格相位的实际对角项。
  纯 PM 的分辨率由网格决定，不能再指定正的粒子软化。
- 周期网格的 `origin` 决定网格相位。移动整数个周期后网格不变，移动不足一格的
  距离可以检查对质量赋值的敏感性。比较短程方法时请用同一个原点。原点很远时，
  网格会分别约化坐标和原点，以保留输入中可分辨的相位。
- 周期 PM 可选 `poisson="spectral"` 或 `"discrete"`，独立力网格可选
  `gradient="spectral"` 或 `"centered"`。Nyquist 频率上的奇阶导数符号为零。`compensate=True` 除去赋值和
  采样的两个窗口，可能放大 Nyquist 附近的噪声。纯 PM 默认关闭，高斯分裂默认开启。
  `interlace=True` 在偏移半格的两套网格上分别做匹配的沉积与采样，再取平均，
  抑制奇数混叠项。请同时以网格加密和移动样本检查收敛。
- 孤立 PM 传入 `boundary="isolated"`、边长 `box_size` 和可选的下角点 `origin`。
  全部源和目标必须落在这个闭立方体内。零填充卷积用自由空间核及其导数，原点
  采用单元平均值。这里不使用周期镜像、背景扣除、窗口补偿或交错网格。
- 固定场轨道测点可用 `assignment="pcs", gradient="potential"`，解析求出三次插值
  势的导数。适用于孤立和周期 PM，以及三种分裂方法的网格部分。格点接缝处
  一、二阶导数都连续。每套网格只保留一个通道，也能计算潮汐张量。匹配行会
  完整扣除随亚格位置变化的网格自项，含自力和剪切分量。此选项放弃成对反对称性，
  相对点质量场的误差可能增大。请分别检查轨道能量和瞬时力。检验动量时使用默认
  梯度策略。此选项不能和加权局部细化同时使用。
- 分裂方法使用谱长程势。对点质量，$\exp(-k^2 r_s^2)$ 匹配短程核
  $\mathrm{erfc}(r/(2r_s))/r$。`split_scale` 设置 $r_s$，默认为 1.25 格。
  短程势在截断前的最后十分之一区间平滑降至零。可在 $[5r_s,L/2]$ 内指定
  `cutoff`，或用 `tolerance`（默认 $10^{-9}$）估计。样条支撑必须在渐消区之前
  结束。Plummer 分裂要求源长度统一且目标长度不超过该值。长度不同时可用 Ewald。
  不再给分裂力额外叠加周期修正。
- `refinement=MeshRefinement(centre, width, mesh)` 给 P³M 增加固定的局部网格。
  加权区域外要留出粗层截断距离。母网格仍包含所有源。每个粒子对的修正比例在
  细化立方体每边外侧各十分之一处平滑降低，请重点检查该带内的收敛性。包括细化
  权重在内的网格插值会让采样力与采样势的梯度存在离散误差。

## 内存与验证

质量赋值、网格采样和网格自项校正均限制每批处理的行数。交错网格与潮汐分量
共用约化后的测点坐标和匹配行。内部网格分批保留完整接收树，全体粒子的 FMM-PM
自引力计算仍可用对称开树。若要对整个求解器分批，可设置 `block_size`。

`block_size` 限制每批目标的临时数组，不缩小最终结果或源缓存。
`max_mesh_bytes` 默认 2 GiB，用于估算场和 FFT 工作空间，包括按需构建的潮汐场、
填充和局部细化。确认容量后才考虑关闭此检查（`None`）。实际峰值还包括源、
输出和库的工作区。`threads=0` 继承原生运行库设置。正值是上限，最多使用 CPU 数目对应的线程数。
小批次可能串行执行。
`fft_workers` 在零线程设置下默认为 1，否则默认等于有效线程上限。避免嵌套
占满所有核的线程池。

选取相同边界和软化的直接求和或 Ewald 作为参考。检查长尾、抵消处的绝对误差、
有限差分，以及适用场景下的净力。改变源的聚集程度或目标数后重新比较。另见
[性能测量](../../benchmarks/gravity.zh-CN.md)、[方法依据](../../docs/adr/0088-gravity-solvers.zh-CN.md)、
[重叠粒子组](../../docs/torque.zh-CN.md)、[张量维里分析](../../docs/tensor_virial.zh-CN.md)
和[轨道所用的物理场](../../docs/orbits.zh-CN.md)。
