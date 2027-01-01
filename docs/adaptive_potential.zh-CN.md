# 按科研任务选择静态引力势

[English](adaptive_potential.md) · [完整示例](../examples/adaptive_potential.py) · [验证与代价](adaptive_validation.zh-CN.md) · [方法决策](adr/0089-adaptive-expansion.zh-CN.md)

先确定**目标位置、引力规则和影响结论的误差**。总加速度均方根误差很小时仍可能漏掉整根棒。
内盘拟合良好也无法保证晕轨道的精度。

[固定拟合](orbits.zh-CN.md)的默认值、签名和文件格式不变。数组或快照直接用
`fit_adaptive_potential`，测量图用 `AdaptiveExpansion`。两者均返回独立的
`PotentialModel`。自适应模型附带 `quality` 记录，**使用前先检查总通过标记**。

## 运行可复现实验

在仓库根目录执行以下命令，输出目录应为新目录。

```sh
uv run --no-sync python examples/adaptive_potential.py --output .cache/abe-smooth
uv run --no-sync python examples/adaptive_potential.py --particles --output .cache/abe-particles
```

[示例](../examples/adaptive_potential.py)写出 `field.npz`、`candidates.csv` 和 `summary.json`。
CSV 逐候选列出参数、估算代价、分区 P95 和 Pareto 前沿归属。表中的通过标记仅代表选模，
总判定请查阅 JSON。示例重新加载势，在留出样本上重算误差。通过后才积分两条示踪轨道。第一条命令用解析真值，
可以不安装原生引力解算器。第二条检验软化后的有限粒子场，保留未达标的结果以供检查。

## 在同一物理坐标系内拟合

先定心、展开周期边界，把盘面转到 xy 平面。位置用 kpc，质量用太阳质量。所有源和目标应使用
相同变换。研究记录中还需保存实际中心、速度零点、旋转、孔径和粒子 ID。`frame` 只记录
坐标系名称，不执行变换。

```python
import numpy as np
from pynbodyext import properties as p

# sim 给出引力源，tracers 给出初始条件。
train = p.potential_targets("2 kpc", nphi=32)
train["orbit starts"] = tracers["pos"][:64]
check = p.potential_targets("2.1 kpc", nphi=37, phase=0.51)
fit = p.fit_adaptive_potential(
    sim, targets=train, validation=check, softening="250 pc",
    limits={"force": 0.04, "tangential": 0.20,
            "bar": {"m2": 0.08, "m2_phase": "3 deg"}, "disk": {"vertical": 0.06}},
    max_candidates=48, max_terms=12000, evaluations=1_000_000,
    frame="centre of the galaxy, frozen disc axes",
)
q = fit.quality
print(q["passed"], q["selected"], q["pareto"], q["reference"]["passed"])
for stage in ("selection", "validation"):
    print(stage, q[stage]["score"], q[stage]["failed"])
```

`core`、`bar`、`disk` 和 `halo` 是四组示范环的名称，不代表已识别出的物理结构。
默认按入选源的加权半质量半径定标。中心点质量或嵌在大晕中的盘应另给物理采样点。
位置数组形状可为 `(..., 3)`。用映射命名区域，用嵌套阈值覆盖特定区。初始条件只检验
起点，要评估整条轨道还应沿代表性轨迹另取样本。

验证点必须与选模点分离。网格覆盖、工作量和候选评分只采用选模位置。留出检验失败时
不会改选模型。若据此发起新搜索，请使用新验证点。柱坐标网格不外推，验证、积分或
求值越出获选网格都会报错。应预先规划全实验所需范围。

若要给空间变化留出余量，可给选模和留出样本使用不同的区域名。例如设置
`targets={"fit_disc": train["disk"]}`、`validation={"test_disc": check["disk"]}`
以及 `limits={"force": 0.04, "tangential": 0.10, "fit_disc": {"tangential": 0.05}}`。
这要求选模环的切向误差控制在 5% 内，独立留出环按 10% 验收。应在查看留出结果前
确定两项预算。预留比例取决于实验设计，不能据此推断统计覆盖率。
研究微弱力矩时，还应在不同高度和半径重复检验。

### 明确参考真值

| 目标 | 参考场及解释 |
| --- | --- |
| `particles`（默认） | 显式给出正的 `softening`，单位 kpc。使用相同源质量和核。Plummer 取尺度长度，样条核取**完整支撑半径**。查询位置为外部测试粒子，重合源也贡献软化后的势。 |
| `smooth` | 另给独立的 `reference`。数组接口接受函数或数值元组，计算器使用数值元组。依次为势、加速度、可选密度、可选势的 Hessian。先拼接选模区域再拼接验证区域，各自按插入顺序。形状依次为 `(N,)`、`(N,3)`、`(N,)`、`(N,3,3)`。 |

势的单位为 (km/s)²，加速度为 (km/s)²/kpc，密度为 Msol/kpc³，Hessian 为 (km/s)²/kpc²。
统一取无穷远处势为零，也接受可转换的带单位数组。球谐 SCF 使用未软化的粒子投影。
与软化直接求和的差异包含引力规则的差异。相同粒子上的独立查询检验空间逼近，
评估散粒噪声还需要独立粒子实现、解析密度等证据。外部真值的求解器状态标为未经核验。

`reference_theta=0` 使用原生直接求和，`0 < reference_theta <= 1` 使用树，
`multipole_order` 可取 0 到 5。每组样本的每个区域最多抽 `reference_checks` 个点
（默认 4），用独立的 NumPy 分块内外壳层积分核查。`q["reference"]` 中记录核查位置
索引、分区残差、半径范围与容差。每区力误差 P95 均需通过 `reference_limit`（默认 0.01）。
研究力矩时可设 `reference_limit={"force": 0.01, "tangential": 0.05}`。
如果每个核查区域都有完整圆环，可增加 `"m2": 0.03`，并将 `reference_checks`
调大以涵盖完整圆环。缺少必需诊断会导致核查失败。研究微弱力矩时优先使用直接求和，并加密方位采样复查。
少量核查点不能担保其余位置。要求密度或潮汐误差时会对全部目标计算独立核导数，代价较高。

显式设 `reference_theta="auto"` 时，源数不超过 25,000 就直接求和。
超过时依次尝试 θ = 0.5、0.25、0.125，采用首个满足所有选模区参考核查的设置。
三次均未通过则回退到直接求和。`q["reference"]["calibration"]` 保留各次比值和判定，
`q["reference"]["theta"]` 记录实际开角。留出检验可以判参考不合格，但不能调整开角。
目标点很少时建树可能开销较高。设为零可固定使用直接求和。

## 控制拟合规模

`candidates="scf"` 对 Hernquist 和 Plummer 两种基底分别从分量半质量半径估算尺度，
比较半倍、一倍和两倍尺度。候选包括单极项、`(nmax,lmax)=(4,2)` 和 `(8,4)`、
轴对称、反射对称及滤波方案。匹配尺度下还会复用同一次投影，检查 (4,0) 与 (8,0)，
在五项或九项系数预算下提高球对称剖面的径向分辨率。
`candidates="cylindrical"` 比较向中面和轴线加密的
13 和 25 节点嵌套网格，12 和 24 个方位样本，`mmax` 取 0、2 或 6。
源数不超过 25,000 时比较直接求和与 θ=0.4，更多源时比较 θ=0.25 和 0.5。
`"auto"` 合并可用方案。网格要求分量内部共用一个软化长度。
使用独立光滑参考场的 SCF 可以省略软化。

若要研究局部扰动，可保持网格节点不变，显式比较 `mmax` 取 32、64、96 和 128，
例如分别配合 `nphi=384` 和 512。独立验证环的采样数应大于最高阶数的两倍，
之后再加密方位采样复查。对总力贡献很小的窄结构也可能需要很多阶。
自动候选保持较小范围，避免默认跟随单个粒子的扰动。
参见[伴体对照实验](adaptive_validation.zh-CN.md)。源码环境使用超过 32 阶的网格前，
请[重新编译原生扩展](../cpp/README.zh-CN.md)。旧版无法求值这类网格。

对于中心致密源，只有当所有正质量粒子都**严格**位于原点并共用同一个 Plummer 软化长度 ε 时，
`"auto"` 才使用 `{"kind": "central_mass"}`。分量内数值完全一致的逐粒子长度数组也可用。
解析势 −GM/√(r²+ε²) 直接存为质量 M 的 Plummer 单极项，跳过采样噪声估计。
在该尺度上把 δ 函数按普通无软化 SCF 投影，首个系数为 16M/(3π)。偏心源、不同长度或样条软化核
显式请求 `central_mass` 时会报错。全样本半质量半径为零时需要另给目标位置。

若要解析薄盘或增加阶数范围，可显式给候选。下例假定 `xyz` 和 `mass` 为物理量数组，
布尔掩码来自**同一批行**且互斥。

```python
r = np.linspace(0, 16, 65)
z = 0.2 * np.sinh(np.linspace(-np.arcsinh(6 / 0.2), np.arcsinh(6 / 0.2), 33))
grids = [
    dict(kind="cylindrical", radii=r[::stride], heights=z[::stride],
         nphi=nphi, mmax=m, theta=0.35)
    for stride, nphi, m in [(2, 24, 4), (1, 48, 4), (1, 48, 12)]
]
parts = {
    "stars": dict(selection=is_star, candidates=grids, softening=0.2),
    "halo": dict(selection=is_dm, candidates=[
        dict(basis="hernquist", scale_radius=12., nmax=n, lmax=4, shrinkage=1.)
        for n in (4, 8, 12)
    ], softening=0.4, weight=1.),
}
field = p.fit_adaptive_potential(xyz, mass, components=parts, targets=train, validation=check)
print(field.quality["source_mass"], field.quality["excluded_mass"])
```

每个分量可指定 `selection`、正标量 `weight`、`softening`、`kernel` 和 `candidates`。
快照可用族名。计算器还可用不单独变换坐标系的过滤器。逐粒子软化长度对应掩码前的完整
输入。掩码相交或重复选中同一快照行会报错，遗漏的质量会列出。数组的每一行视为不同来源。
风粒子可以参与引力而不作恒星示踪粒子。按孔径划分不等于识别出物理核球。
手动相加模型时，使用者负责来源互斥。相加会去除旧质量判定，请用 `p.potential_quality`
复核合成场。

`max_terms` 限制保留的实数系数数目，不计对称性禁用的 SCF 项。`max_candidates` 限制
调度的候选组合数。部分搜索可能漏掉更好的组合。总系数上限排除部分组合时，按系数数目
从小到大补充尚未试过的可行组合。如果候选预算容得下所有可行组合，就会逐一检验。
`search.get("budget_replacements", 0)` 记录补入的数量。`search` 列出可能、域内、调度及实际
评估的数量，以及共享投影和引力采样数。单分量逐个处理，复合搜索复用分量场，先合力再评分。
同一基底、尺度和源坐标系才可复用投影。网格采样还要求引力规则与求解设置一致，节点重合，
方位步长兼容。`gravity_samples` 记录网格圆环采样条目，`gravity_queries` 为轴线上每个高度
只算一次后的实际查询位置数。以 `bootstrap_` 开头的同名字段统计质量重采样的工作量。
不同求解设置或质量抽样间仅共享坐标。每个活动分量最多缓存 64 MiB 的网格坐标模板。

Pareto 前沿比较独立拟合工作量、每次求值工作量及最差归一化误差。工作量是确定性估计。
SCF 按稠密模式和源数估算，网格按直接相互作用或估计树访问量加样条代价计算。
[性能报告](adaptive_validation.zh-CN.md)另列实测耗时。达标候选中最小化
`fit_work + evaluations * evaluation_work`。全部未达标时优先诊断完整者，再选超标
最小者。必要诊断缺失时判失败，评分为 `None`。总通过要求选模、可选留出检验和适用的
粒子参考核查全部通过。

## 读懂误差与滤波

- `regions` 列出数量、中位数、P90、P95、P99、最大值与均方根。各区独立检查 P95。
  `absolute` 为矢量残差的模。`relative` 除以非零参考力的局部模。`force` 还计入零点，
  此时取区域均方根和 `force_floor` 的较大者定标，另查零点最大偏差。数值下限考虑
  舍入误差。`direction` 由叉积、点积求角度，单位为度。
- `radial`、`tangential`、`vertical` 和 `torque` 分别按本区域该分量的参考均方根归一化。
  单位质量力矩为 `R a_phi`。分量为零时回退到总力尺度，力矩另乘力臂。
  同看 `*_zero`、`*_scale` 和 `*_absolute`。轴线上报告垂向力，绕轴力矩为零，
  径向和切向方向无定义。
- 至少五点的均匀环可测成对傅里叶诊断。`m1`、`m2` 比较切向力复系数，参考振幅超过
  下限时按该振幅归一化，否则使用力尺度。`m2_phase` 为折返相位差的一半，单位为度。
  若拟合漏掉真实信号，相位检验不能通过。如果整个区域的参考力为零，任一环上有非零
  残差时需采用绝对误差或指定有物理意义的 `force_floor`。
  方位数应大于最高谐波阶数的两倍，并加密检查
  参考场。N 个节点上 `N−m` 阶可能混入 m 阶。
- `angular_resolution` 只使用完整均匀的圆环。`minimum_rms_by_m[j]` 是在每个圆环上
  分别拟合 1 到 j 阶正余弦对后，全部采样点能达到的最小切向力 RMS 残差。
  周期势的切向导数没有常量项。曲线最高到 128 阶，且必须低于采样最疏圆环的奈奎斯特频率。
  各项单位均为加速度。信号不趋于零时，可除以 `reference_rms` 得到相对值。
  在模型的 `mmax` 处，查看 `minimum_rms`、保留频率内的失配 `in_band_rms`、
  拟合场的带外分量 `leakage_rms` 和总残差 `residual_rms`。采样不足时前三项无值。
  若带外分量可忽略，总残差平方等于前两项的平方和。下限高时可考虑增加 mmax。
  径向和对称性约束可能使模型达不到该理想下限。离散 RMS 不能约束 P95，也无法区分噪声和真实结构。
- 自适应默认要求 `force=0.05`、轴外 `tangential=0.25`，环上 `m2` 沿用切向力阈值。
  按任务显式设值。研究单边不对称时增加 `m1` 与 `m1_phase`。
  独立使用 `potential_quality` 可以只检查指定阈值。
- 两种表示均从同一标量势求力。泊松诊断比较加速度散度的负值与独立标量拉普拉斯差分，
  记录负密度个数。物理解读前还应比较独立密度。`mass` 检查 SCF 渐近单极质量。
  若模型含 Hernquist 分量，`cusp_origin` 记录恰在原点的目标数。原点势有定义，
  约定为零的径向矢量无法通过力检验。应在原点两侧分别核查。
  有界网格没有远场推断。尖点、轴线上不够光滑的高阶项及域边缘可能无法求导。
  用不同步长复查 `fit.tidal_diagnostics(points, step="1 pc")`。
  潮汐张量取势的负 Hessian，正本征值表示拉伸。

球谐统计 `source[name]["statistics"]` 保留对称性约束后的原始系数、方差以及 `cross`
余弦槽中的同对协方差。固定总质量 M 时，第 i 行对系数 c 的影响量为 `m_i (f_i − c/M)`。
累加其外积并乘 `N/(N−1)`。质量不等时检查 `effective_count = M² / sum(m_i²)`。
该模型假设各行独立，不估计完整的跨模式协方差、粒子相关性和模型系统误差。

`bootstrap=2..256` 时对粒子计数做 Poisson(1) 抽样，将正总质量的样本重新归一到原质量，
记录有效次数。网格每次抽样的质量改变，需重建求解器，应单独预算。零次时不估计网格噪声。
按分量名称排序，从 `seed` 开始编号，网格随机流使用 `[component_seed,1]`。

候选的 `shrinkage` 参数 λ 默认零。观测的成对功率 P 和噪声迹 V 给出增益 `P/(P+λV)`。
`significance` 为描述性的有界比值 `P/(P+V)`。`noise_dominated` 表示 `P<V`。
网格按节点体积加权积分，每个谐波在空间上使用同一个增益。球谐首个单极项和网格均值受保护，
默认还保护 m=1,2。可用 `protect=((0,1,1),(0,2,2))` 指定单个 SCF 系数对，
也可用整数阶保护两种表示。对称性和截断仍可能去掉某个模式。实际滤波系数见
`fit.components`。请用已知非对称扰动验证滤波。

## 保存、筛选与比较

```python
from pynbodyext.calculate import Pipeline

recipe = p.AdaptiveExpansion(train, validation=check, softening=0.25, candidates="scf")
graph = Pipeline({
    "field": recipe,
    "check": p.PotentialQuality(source=recipe),
    "tide": p.PotentialTides([[2., 0., 0.]], step=0.001, source=recipe),
})
result = graph(sim)
result["field"].save("selected.npz")
restored = p.PotentialModel.load("selected.npz")
report = p.replay_quality(restored)
```

第二版归档保留所选表示、参考值、目标顺序、候选参数、代价、滤波和决策，不含源快照。
需重新拟合时使用可信数据和固定结果的 [Study](database.zh-CN.md)。
`replay_quality` 重新检验一组样本，默认优先留出集。`PotentialQuality` 还列出
原始判定和求解器状态。修改复查阈值不会改变存档。

[轨道与频率图](orbits.zh-CN.md)、[恒星特征](stellar_decomposition.zh-CN.md)和潮汐诊断
均携带 `potential_quality` 和 `in_sample_bounds`。后者只表示粗略空间包围范围。
还要检查完整路径、时长、采样与步长收敛。势未达标时保留原始谱线和圆度，轨道族标为
未分类，恒星警告增加 `potential_budget_failed`。在初始位置、已完成步的端点或保存的采样点越界时，
相应轨道也不再标注轨道族和稳定性。减少输出次数不会隐藏完成步的越界，但仍可能漏掉检查点之间的越界。恒星位置及有效的等能量圆轨道超出范围时分别警告
`potential_outside_sample` 和 `potential_circle_outside_sample`，后者可逐行查看
`circle_in_sample_bounds`。潮汐分析检查 `stencil_in_sample_bounds`，它还考虑两个步长下的全部偏移点。用
`lines.relation_stability((1, -1, 0), finer_lines)` 查看整段、两半时间窗和重复测量的
归一化失谐范围，用 `signed_detuning` 查看偏差方向。重复测量所声明的参考系须一致。
稳定整数比本身不能证明共振俘获或混沌。

构建[轨道库](schwarzschild.zh-CN.md)时可将势模型传给 `build_library`，或用
`OrbitOccupations` 归约已有积分轨迹。`model.compile()` 返回的函数保留拟合判定。外部函数没有该记录。
两条路径都在缩减驻留时间样本前保留完整积分检查。拟合未通过或轨迹越出采样范围时，
相应轨道族保持未分类。用 `lib.valid & lib.in_sample_bounds & lib.potential_quality["passed"]`
同时要求积分有效和通过这项科研筛选。原始驻留列仍可使用。直接从静态模型积分的轨道库
也会给出匹配圆轨道的 `circle_in_sample_bounds`，单独的轨迹没有圆速度曲线。

测量[作用量与导引中心](actions.zh-CN.md)时，可在显式 SCF 候选中指定
`symmetry="axisymmetric_even"`，在模型选择时就检验偶数阶带谐场。
候选组只含此对称性时投影会跳过无用模式，混合组仍共用完整投影。
轴对称力不产生绕轴的力矩，须确定所需的参考力。
[迁移比较](migration.zh-CN.md)可用 `step.field_support()` 检验两端的覆盖与判定。
合并样本前分别检查各次拟合。

`field.quality_summary()` 可在不传入新位置时取得判定。数值场的 `field_id` 标识系数。
即使最差分数没有变化，`fit_settings_id` 也能区分拟合选项、分量设置和分区预算。
新拟合按输入顺序记录逐源软化长度与布尔掩码的摘要，摘要不能证明不同快照中的粒子身份相同。

跨时刻用 `first.coefficient_difference(second)` 得到滤波前的第二组减第一组。
保持基底、尺度、阶数、对称性、网格、单位、网格采样引力规则、分量定义及坐标系一致。
另行核查轴向、中心和源身份，标签相同不能证明对齐。自适应选择不同时应在固定参考基底下重拟合。
