# 暗晕密度最陡斜率与首次远心点

[English](splashback.md) · [可运行示例](../examples/splashback.py) ·
[设计依据和文献](adr/0076-halo-boundaries.zh-CN.md) · [粒子历史](gas_and_histories.zh-CN.md)

在仓库根目录运行 `uv run --no-sync python examples/splashback.py`。
示例恢复出 110 kpc 的内部分量截断尺度，总密度斜率在约 204 kpc 处最陡。
另一组独立的 144 条偏心轨道给出的首次远心半径第 75 百分位约为 17 kpc。

测量球形过密度边界时，在已居中的样本上调用
`VirialRadius(overdensity=200, rho_def="critical")`。搜索上限取最远粒子中心距的两倍，
解释外部解前应核查径向覆盖。若多个壳层满足密度方程，检查报出的候选半径，
再明确指定 `root="inner"` 或 `root="outer"`。配方会记录选根方式。
请与下表三种测量分开报告，详见 [ADR-103](adr/0103-catalogue-and-history-boundaries.zh-CN.md)。

| 要回答的问题 | 所需数据 | 测量量 |
| --- | --- | --- |
| 所选物质的密度在哪里下降最快？ | 同一时刻的完整球壳 | `density_steepening(...).radius`，$R_{\rm steep}=\arg\min d\ln\rho/d\ln r$ |
| 拟合的内部分量在哪里截断？ | 参数受到约束的双分量拟合 | `r_trunc`，即模型参数 $r_t$ |
| 落入的粒子通过近心点后，在哪里首次折返？ | 覆盖落入和折返过程的轨迹 | `splashback_radius(...).radius`，在指定时刻和百分位 $p$ 定义的 $R_{\rm sp,p}$ |

这三个长度可以各不相同，接口不假定它们之间有普适换算关系。
`status != "ok"` 表示没有可报告的斜率极小值或动力学半径。成功时也要检查警告。

## 一个输出时刻

先以暗晕为中心选取足够大的区域，范围要明显超过预期边界。
纳入暗晕周围的粒子，包括成员表以外的物质。处理周期坐标时，用
`ShiftPosTo(center).then(WrapBox(boxsize=L, convention="center"))` 先减去中心，再将相对坐标折回中心像。
整套[参考系变换](../pynbodyext/transforms/README.zh-CN.md)只应用一次。对于原始周期快照，
`Pipeline({"slope": plan}).transform(frame)(sim)` 负责应用变换并恢复原始位置。
若直接调用变换，请保留句柄并在 `finally` 中调用 `handle.revert()`。
最外层完整球壳应位于半盒长以内，且不超出截取区域。球壳体积检查无法发现缺失的立体角或遗漏的粒子类型。
各时刻应采用一致的粒子选择，并在混合分辨率区域检查低分辨率粒子的质量占比。

```python
from pynbodyext.calculate import Bin1D

def density_boundaries(sim, edges, r200m, complete, rho_background):
    shells = Bin1D("r", edges=edges)
    limits = {"search_kpc": (0.7 * r200m, 2.35 * r200m),
              "coverage_kpc": (0, complete), "resamples": 256, "seed": 7}
    profile = shells(sim.dm).profile.select("mass.density", "mass.disp", "count", "measure")
    local = profile.post.density_steepening(window=13, **limits)
    fitted = profile.post.density_steepening(method="truncated", background=rho_background, **limits)
    return local, fitted
```

`edges` 与 `sim["r"]` 同单位。若坐标用物理 kpc，可尝试
`np.geomspace(0.15, 4, 73) * r200m`。搜索区间和覆盖范围始终用物理 kpc。
背景密度使用该时刻所选物质的平均密度，单位为 $M_\odot\,{\rm kpc}^{-3}$，默认值为零。
批量比较时，可只测量一次这四列，再用不同设置调用 `profile.post.density_steepening(...)`。
剖面会保留单位换算所需的上下文。`local.settings` 保存解析后的参数，可以用
`profile.post.density_steepening(**local.settings)` 重放。实时测量一次时，也可以构造
`shells.profile.post.density_steepening(**limits)`，运行前加上 `.filter(FamilyFilter("dm"))`。

- `local` 在每个连续的奇数宽度窗口内，用三次多项式拟合密度对数与球壳几何中心半径对数的关系，
  再用二次曲线细化有两侧支撑的斜率极小值。若对数壳宽不等，先从窗口首尾两壳估计参考幂律，
  据此修正各壳体积平均的影响。这能消除纯幂律的偏差，但宽壳内的曲率仍可能移动极小值。
  默认窗口为九个壳层。
  搜索区间两侧各预留至少半个窗口。改变分箱数和窗口宽度以检查稳定性。
- `truncated` 使用包含整个搜索区间的连续有效壳层拟合。可通过 `coverage_kpc` 或分箱网格限制拟合范围。
  模型采用 [Diemer (2023) 公式 9–10](https://arxiv.org/abs/2205.03420)，外部分量采用有限径向范围内的近似。

$$
\rho(r) = \rho_s \exp\left[
-\frac{2}{\alpha}\left((r/r_s)^\alpha-1\right)
-\frac{(r/r_t)^\beta-(r_s/r_t)^\beta}{\beta}\right]
+A(r/r_p)^{-s}+\rho_{\rm bg}.
$$

拟合时固定 $\alpha$、$\beta$ 和背景密度。前两者默认为 0.18 和 3，可在调用时修改。
参考半径 $r_p$ 是拟合范围两端的几何平均。模型对球壳体积积分，以 0.1 为自然对数密度噪声下限，
对对数残差做稳健拟合，最后对连续的**总密度**求导。
检查 `parameters`、`model_density` 和 `rms_log_density`。拟合缺少约束时不报告 $r_t$。
若拟合有约束，即便没有斜率极小值，也可以得到 $r_t$。

有效球壳的内半径和密度均为正，有效粒子数
$N_{\rm eff}=(\sum m)^2/\sum m^2$ 至少为 `min_effective`，默认 10。
查看 `mask`、`log_slope` 和 `candidate_radii`。数据缺口、极小值落在边缘，
或斜率向任一端回升的幅度小于 `min_depth`（默认 0.1）都可能导致无检出。
`multiple_minima` 提示存在多个候选极小值。局部法至少需要 `window + 2` 个有效球壳，拟合法至少需要九个。

`resamples` 至少为 2 时，对各壳层乘以相互独立、均值为 1、方差为 $1/N_{\rm eff}$ 的伽马随机数。
每次重复搜索，或以原拟合解为起点重新拟合。`interval` 和 `truncation_interval` 分别报告条件分布的第 16 至 84 百分位。
每项都要求有实测值，且相应的成功抽样至少有两次、占比不低于一半。`resample_success` 统计检出极小值的次数，
`truncation_success` 单独统计截断参数受到约束的拟合次数，后者包括未检出斜率极小值的拟合。
这类区间没有计入壳层相关性、定心、子结构、背景和方法选择造成的误差。

## 多个输出时刻

从演化中的边界（通常取 $R_{\rm 200m}$）以外开始跟踪同一批稳定 ID，
至少持续到候选远心点之后两个输出。**每个时刻**的选区都要足够大。
只选择最终暗晕的成员会优先遗漏远心半径较大的粒子。早期缺失或成员筛选可能使后续整段首次轨道失去判定依据。
若暗晕身份发生跳变，应当中断分析。

```python
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParticleSample, particle_trajectories, splashback_events

def measure_passages(outputs, ids, ages, centers, boxes, radii, coverage, max_step):
    sample = ParticleSample(ids, include_velocity=False).filter(FamilyFilter("dm"))
    frames = {k: None if sim is None else sample(sim) for k, sim in outputs}
    tracks = particle_trajectories(frames)
    return splashback_events(
        tracks, radii, times_gyr=ages, centers_kpc=centers, boxsize_kpc=boxes,
        coverage_kpc=coverage, max_step_gyr=max_step,
    )
```

`outputs` 依次给出快照编号和快照对象，已知缺帧用 `None`。
以快照编号为键提供宇宙年龄（Gyr）、物理中心向量、物理立方盒长、进入半径和完整覆盖的外半径（均用 kpc）。
除中心以外的长度也可以是常数。已定心坐标可省略中心，孤立数据可省略盒长。各时刻须保持坐标轴方向一致。
逐时刻换算原始共动目录中的坐标与盒长，包括 $a$ 和 $h$ 因子。粒子查询会换算实测字段。
每个输出都相对于当时的暗晕中心重新计算最小像。
示例跳过速度读取。需要速度约束时，用默认的 `ParticleSample(ids)`。
所有实测帧必须采用相同选项。仅查询位置时，`velocity=None`，无法给出相对速度、冲压或六维相空间密度。

对于已离线保存的[主分支 StudyTable](database.zh-CN.md)，可用
`tracks = particle_trajectories(table, "dm")` 代替逐帧查询。该列在各时刻应保存相同 ID 查询的
`ParticleSample` 结果。用 `table.timeline.cell((snap, number), "dm")` 查看原始测量。
`events.refs` 和 `frame_reasons` 保留来源和缺失原因。检查研究实际能够访问哪些粒子，尤其要留意只包含成员的分支。
默认遇到跳号即中断，除非明确放宽 `max_snapshot_gap`。
应根据时间收敛性检验设置 `max_step_gyr`。省略该上限或覆盖范围时会记录警告。

### 按粒子查验依据

1. 进入要求从 $r\geq R$ 变为 $r<R$，同时物理距离减小。起始时已在内部记为 `left_censored`。
   仅因边界扩张而进入记为 `boundary_sweep`。
2. 转向前后各需连续两段径向变化，且两侧变化方向相反。默认最小径向变化量是进入时边界半径的 2%。
   对近心点，还要求在转向附近采样到与进入前最后一个外部方向相差至少 60° 的位置。
   可用 `max_pericentre_cos=None` 关闭该同侧振荡检查。这些判据会选择特定粒子群，可能遗漏掠过外围或采样稀疏的轨道。
   若入界前已有连续两步内落、两步外移的折返，且相对这两步内落的起点通过角向检验，
   则记为 `prior_reversal`，该粒子后续的观测保留为无法判定。
3. 默认按真实时间间隔局部拟合二次曲线。相邻两个样本并列时取时间中点，顶点不可靠时保留采样极值。
   `pericentre_sampled` 和 `apocentre_sampled` 标记这两种情况。
   `*_bracket` 给出夹住事件的一对快照编号，缺失端点用 −1。
   `*_span` 是相对区间两端的最大半径偏移量（kpc），用于诊断采样，不具有置信水平含义。
   使用远心点两侧样本的笛卡尔相对位移插值得到方向，同时在这两帧之间线性插值有效覆盖半径。
   换算单位后仍排除恰在半盒长处的点。
4. 可选的 `velocity_frame="proper"` 使用包含膨胀项的物理速度。
   使用 `"peculiar"` 时还需提供 `hubble_kms_mpc`。若速度尚未转到暗晕静止系，提供相同约定下的
   `center_velocities_kms`。物理速度须与位移采用同一周期镜像。只在本动速度情形加上 $H(t)\,\Delta\mathbf r$。
   速度反向区间内，用 $2\,\Delta\mathbf r\cdot\Delta\mathbf v$ 约束 $r^2$ 的三次插值。
   同一轨道段中更早的速度反向、驻点曲率矛盾或速度反向落在并列极值区间外都会阻止转向确认。
   启用速度约束时，`first_infall` 还要求物理径向速度向内。
5. 逐个检查 `events.reasons`。不能用后续周期代替无法分辨、数据中断或未获确认的首次事件。
   已确认的近心点本身即可支持“已绕行”分类，无需等待远心点。

```python
def populations(events, snapshot, sim):
    particles = sim.dm
    masks = events.masks(snapshot, ids=particles[events.id_field])
    return particles[masks["first_infall"]], particles[masks["orbiting"]], masks
```

四个掩码互斥，分类会用到后续观测。`first_infall` 表示在首次候选或已确认近心点之前观测到的连续接近。
`orbiting` 从已确认的近心点开始，可以包括当前位于暗晕外的粒子。`missing` 表示被查询的粒子在该输出缺席。
`unknown` 包括未追踪的 ID、证据受限或含混的阶段，以及超出可用范围的样本。
保留四类的计数。首次轨道的解释受已观测历史限制，分类不判定引力束缚。

## 时间、方向和近期增长

```python
import numpy as np
from pynbodyext.properties import splashback_radius

def compare_epochs(events, targets, masses, scales):
    axes = np.vstack((np.eye(3), -np.eye(3)))
    for k in targets:
        result = splashback_radius(
            events, k, masses_msol=masses, scale_factors=scales,
            directions=axes, percentile=75, resamples=512, seed=11,
        )
        yield k, result
```

质量用与参考半径定义匹配的总包围质量（太阳质量），尺度因子无量纲。
默认穿越时间为 $t_{\rm dyn}=2\sqrt{R^3/(GM)}$，也可以直接给出 `dynamical_time_gyr`。
若同时提供两段历史，`gamma` 对质量和尺度因子的对数分别按宇宙时间插值，
测量一个穿越时间内的 $\Delta\ln M/\Delta\ln a$。单独读出 `growth_status`。
断档后的首个实测输出可作为增长区间的起点。区间内部有断档或缺少端点时无法测量增长率。
在选择一致、样本充足的时刻和暗晕之间比较 `ratio`、`angular_scatter` 和 `gamma`。
时间窗口重叠会引入相关性，参考密度演化也会造成表观质量增长。

- 每个 ID 只取第一次查询。高斯时间核宽度为 `smoothing * t_dyn`，默认是穿越时间的 0.2 倍，
  在三倍核宽处截断。可按查询顺序提供非负 `weights` 乘以时间权重。
  用加权经验分布的反函数定义百分位。报告 `mean`、`percentile`、`weighted_time_gyr`、`count`、
  `effective_count` 和 `time_weight`。默认有效样本量与时间权重之和都至少为 10。不在端点外推。
  如果主分支时间轴在目标时刻或之前中断，事件样本留空并给出 `incomplete_history` 警告。
  粒子重新出现时，先前已确认的近心点仍能证明它已经绕行。
  `event_time_offset` 表示事件加权时刻与目标时刻相差超过一个时间核宽度。
  样本支持度达标时也可能出现此警告。解释时间趋势前应检查实际加权时刻。
- `spread` 描述加权事件半径分布。`interval` 和 `mean_interval` 对 ID 做等概率自助重采样，并保留其权重。
  这些区间没有计入相关粒子流、漏检、轨道插值和参考系误差。检查 `coarse_sampling`、
  `time_window_clipped`、`interrupted_tracks` 与 `left_censored`。
- 首次远心点归到最近的单位方向。分配事件和积分立体角前统一归一化合格方向，消除长度舍入误差。
  距离相同则选靠前的方向。每个方向单独给出 `sector_status` 和自助区间。
  当方向包围原点且所有分区支持充足时，用 $R_V=\left(\frac{\sum_i\Omega_i R_i^3}{4\pi}\right)^{1/3}$ 对分区常数半径图积分。
  `solid_angles` 用球面度表示。`angular_scatter` 是立体角加权标准差与加权均值之比。
  `volume_interval` 在各分区内重采样。缺测分区保留 NaN。
  旋转和加密方向网格以检验稳定性。离散方向测量无法证明连续焦散面的存在。

数值对照与实测敏感性见[验证记录](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0086/zh-CN.md#验证)。
