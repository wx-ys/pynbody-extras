# 校准投影成分的检出

[English](photometric_calibration.md) · [拟合和渲染](photometric_decomposition.zh-CN.md) · [可运行示例](../examples/photometric_calibration.py) · [验证实验](../benchmarks/photometric_validation.zh-CN.md) · [ADR-091](adr/0091-photometric-calibration.zh-CN.md)

新增的光度成分可能吸收噪声、天光误差或遗漏的结构。通量为零时，它的中心和形状
可能无法定义。[Protassov 等（2002）](https://arxiv.org/abs/astro-ph/0201547)
讨论了这类参数边界为何会使常规似然比阈值失效。应当校准**完整的搜索流程**，
既要衡量没有目标成分时误报的频率，也要检验注入后能找回多少。

## 比较与校准

从仓库根目录运行。这个小例子固定几何，在含相关高斯噪声和掩膜的图像上搜索两个
棒位置角。正式测量时应增加训练和验收样本量。

```sh
uv run --no-sync python examples/photometric_calibration.py --figure calibration.png
```

```python
from examples.photometric_calibration import scene, search
from pynbodyext.imaging.photometry import bootstrap, calibrate, compare

image, control, injected, detector = scene()
models, options = search()
report = calibrate(
    image, models, options=options, null=control, alternative=injected,
    train=39, draws=24, alpha=0.10, seed=683, level=0.90, **detector,
)
print(compare(report.fits["null"], report.fits["bar72"]))
print(report.observed.winner, report.decision, report.p_bounds)
print(report.training_failures, len(report.training), report.threshold_bounds)
print(report.fpr, report.completeness, report.false_negative_rate)
print(report.alternative.parameters["bar72"]["bar.flux"])
```

`compare(a, b)` 在相同观测条件下报告候选减参考的差值。`calibrate` 使用相对
参考模型的**最大改善量**，所以符号相反。本例取 25° 和 72° 两个拟合中改善较大者。
`winner` 记录最佳候选，即使改善量没有超过阈值。判断是否检出应读 `decision`，
可能为 `detected`（检出）、`not_detected`（未检出）和 `inconclusive`（无法判定）。
示例中独立对照有 3/24 超过阈值，注入样本有 24/24 超过阈值，后者的 95% 置信区间
约为 0.86–1.00。还需检查残差结构和选中真实注入模板的比例。检出率很高时，
光度占比仍可能有偏。

若还要从数据选择宿主轮廓，在有棒和无棒两侧都列出**全部**备选轮廓。
例如给 `models` 传入 `disk`、`broken`、`disk_bar`、`broken_bar`，
在 `calibrate` 或 `PhotometricCalibration` 中设 `reference=("disk", "broken")`。
每幅图都重新拟合四个模型。用分数时，改善量是无棒模型最低分减去有棒模型最低分。
每次抽样分别记录最佳无棒模型 `reference` 与最佳有棒模型 `winner`，
同分按标签字典序取首个。自定义改善量应像损失之差一样，换基准也保持排序。
无棒组内部以字典序首个标签为基准，再用该组最佳模型比较有棒候选。
任一参考拟合失败就无法用拟合零假设生成模拟。只有有棒拟合失败时仍可模拟，
该图像的判定保留为未知。

省略两组输入总体，即可用拟合的零假设做条件校准。

```python
conditional = calibrate(image, models, options=options, **detector)
print(conditional.null_source, conditional.decision, conditional.fpr)
```

这段代码给出条件误检率。没有注入样本时，`completeness` 和 `false_negative_rate`
均为 `None`。默认使用 199 份训练对照和 100 份独立验收对照。开放几何时计算量
可能很大。例如将模型设为 `{"null": "bulge+disk", "bar": "bulge+disk+bar"}`，
不固定几何并设 `starts=3`，每次都重新计算矩估计，执行预设模型的棒角度扫描、全部拟合起点、
非线性优化、有界线性拟合、诊断标记、质量筛选和所有候选间的模型选择。

## 选择样本和搜索范围

| 输入 | 计算方式 |
| --- | --- |
| 省略 `null` | 从参考拟合的探测器期望图生成，含 PSF 和天光。参考拟合失败或未通过筛选时，这个期望图不可用。 |
| `null=control` | 输入已知没有目标成分的无噪声探测器期望图。用波段映射表示共用几何的多幅图像。 |
| `alternative=Injection(mean, truth)` | 从完整的注入期望图生成。只关心检出率时可直接传入期望图。 |
| 生成函数 | 每次独立调用 `recipe(rng)`，可改变宿主、深度、朝向或模型失配。返回探测器期望图或 `Injection`。 |
| 序列 | 按顺序使用已经含有噪声的图像或 `Injection`，不重复加噪。共用一个零假设序列时，前 `train` 份用于训练，接下来的 `draws` 份用于验收。 |
| `validation_null=other` | 固定训练阈值，在独立对照总体上测试迁移效果，例如不同深度或没有纳入模型的宿主结构。 |

训练对象和验收对象应相互独立。先按星系划分，再制作裁剪图、投影或重复观测。
对已加噪的外部对照，代码会检查训练组是否与观测或两个验收组共用同一个探测器数组，
包括多波段中的单个波段。此检查无法识别数组副本、重叠视图或来自同一对象的不同图像。
同一张无噪期望图可以独立加噪使用。默认的代入法（plug-in）把干扰参数固定在参考拟合值，
即使模型族正确，秩检验仍可能只是近似。应利用已知零假设、外部对照或干扰参数
网格检验迁移性。改变天光或 PSF 假设时，应按相应探测器设置重新分析。

公共设置定义探测器。用 `options[label]` 分别指定 `fixed`、`bounds`、`ties`、
`shared_center`、`sky`、`starts`、优化器 `seed`、`max_nfev`、`profiles`
和 `backend`。每幅图上的每个候选都重新初始化。将实际用过的几何网格、备选
轮廓和质量筛选保留在搜索中。不能先用观测图选出最佳模板，再只校准该模板。
检验盘成分时，可拟合核球以及核球加盘。检验环成分时，可给同一宿主添加
`{"profile": "ring"}`。同时搜索棒和环校准的是出现**任一种**结构的证据。
若要分别声称检出两种结构，需各自定义对照并处理多重检验。

除非按候选覆盖，优化器使用固定的 `fit_seed`。`seed` 控制样本生成和噪声的
独立随机流。默认按给定方差或协方差生成高斯噪声，或从非负期望抽样泊松计数。
自定义 `noise(mean, rng)` 应返回网格和单位相同的完整观测图。天光只加一次。
原来有效的像素都要保留，原掩膜和无效像素仍会被排除。如需逐次取得
`PhotometricFit`，`recover` 支持相同的候选设置和模拟器。

还可以自行定义注入分布、统计量和优化器。下面沿用第一段代码里的变量，
改变每次注入的棒强度，按 BIC 改善量选择。

```python
from pynbodyext.imaging.photometry import Injection

def population(rng):
    scale = rng.uniform(0.2, 1.2)
    mean = control.with_data(control.data + scale * (injected.image.data - control.data))
    return Injection(mean, {"bar.flux": scale * injected.truth["bar.flux"]})

def gain(reference, candidate):
    return -compare(reference, candidate)["delta_bic"]

trial = calibrate(
    image, models, options=options, null=control, alternative=population,
    statistic=gain, accept=lambda result: "failed_start" not in result.flags,
    train=39, draws=24, seed=700, alpha=0.10, **detector,
)
```

内置统计量包括 `score`、`aic`、`aicc` 和 `bic`。先判断原始目标值差异，
若不超过较大目标值乘以 32 倍双精度机器精度，按平局处理，再计入参数惩罚，
以免把零通量边界上的求和舍入误差当成检出。自定义统计量接收两个收敛的拟合，
返回越大越好的有限数值。共用自定义目标函数时必须显式传入统计量。仍不能直接
比较两个独立存储的自定义目标拟合。自定义优化器遵循[拟合回调约定](photometric_decomposition.zh-CN.md)。
回调应在输入确定时给出确定结果。`workers` 大于一时要保证线程安全。在导入
数值库前设置 BLAS 和 OpenMP 线程数。默认逐次运行。

## 解释失败与阈值

默认只要至少一个起点成功，且最终拟合收敛，就接受这次拟合。检查
`draw.failed_starts`、`draw.flags`、`draw.failed` 和观测图的 `fit.trials`。
数值求解失败的起点保留错误信息。无效的模型、单位和优化器返回值会直接报错。
只要必需候选之一失败或被拒，或统计量不可用或非有限，这次搜索就没有可用得分。
训练样本本身不作检出判定。若拟合后的数值求导或奇异值分解失败，
`uncertainty_unavailable` 标志表示保留已算出的得分，自由参数的区间不可用。
若判定需要可靠的曲率信息，可在 `accept` 中排除带此标志的结果。

设训练次数为 `N`，目标误检率为 `alpha`，取
`k = N + 1 − floor(alpha × (N + 1))`。训练全部成功时，只有观测改善量严格大于
训练样本中第 `k` 小的数才算检出。等价的上尾概率为
`(1 + 训练改善量大于等于观测值的次数) / (N + 1)`。该有限样本规则要求观测与
对照在零假设下可交换。`alpha < 1 / (N + 1)` 时无法分辨目标尾部概率。
例如 `alpha=0.05` 最少需要 19 次，此时阈值是样本最大值。稳定估计尾部需要多得多的对照。

当 `m` 个训练得分缺失时，`threshold_bounds` 使用已有得分中的第 `k − m` 和
第 `k` 小值。秩超出样本范围时，相应一端无界。严格高于上界时检出，不高于下界时
未检出，中间区域无法判定。`threshold` 取有限的上界，否则为 `None`。
`p_bounds` 也考虑缺失值的不同排列。`threshold_ci` 通过二项分布的次序统计量
估计有限训练样本造成的阈值不确定性。重新校准可能得到不同阈值。

每个 `Rate` 都有 `detected`、`not_detected`、`inconclusive` 和 `total` 四个
原始计数。`false_negative_rate` 中计数的事件是漏检。参数覆盖率中计数的事件是
区间包含投影真值。

| 字段 | 分母与含义 |
| --- | --- |
| `rate`、`decided_ci` | 仅在可判定样本中估计比例和精确二项置信区间。全部无法判定时比例为 `None`。 |
| `bounds` | 将无法判定的事件分别全部视为未发生和已发生，以**全部**样本为分母得到经验比例范围。 |
| `ci` | 对上述两种极端计数取精确二项置信限，考虑在当前阈值下验收样本量有限的影响。 |

二项区间假设每组验收样本独立同分布。不同深度、倾角或总体应分组报告。同一星系
的多个视角相互依赖。单次实验不能保证整个巡天的误检率。

## 验证参数区间

```python
refits = bootstrap(
    image, models["bar72"], draws=99, level=0.90, seed=742,
    **options["bar72"], **detector,
)
fraction = refits.intervals["Bar/T"]
print(fraction.interval, fraction.n, fraction.total, refits.failed)
print(fraction.core, fraction.envelope, fraction.contains(injected.truth["Bar/T"]))
```

用拟合得到的探测器期望图重新生成观测，再逐次重拟合**事先指定**的 72° 模型。
百分位区间以选定的模型族、干扰参数估计值和噪声方案为条件，不包含此前模型选择
的不确定性。偏差衡量重拟合值相对原拟合值的位移。`interval` 只使用有限且可辨识
的结果。将缺失结果放到所有可能的位置，所得区间的交集为 `core`，最外边界为
`envelope`。`contains(truth)` 返回 `True`、`False` 或 `None`，最后一种表示
覆盖情况无法确定。检验角度前以估计值为中心展开真值。普通椭圆的周期为 180°，
含奇数阶谐波时可能需要 360°。

外部真值检验可读 `report.alternative.parameters[model][field]`。它给出可估计次数、
提供真值的次数、偏差、均方根误差，以及 `level` 下的**局部高斯误差区间**覆盖率，
也统计没有胜出的候选。误差无定义或固定参数的形式误差为零时，覆盖情况无法判定。
为保守起见，任一参与计算的通量不可辨识时，偏差和 bootstrap 汇总排除该波段的比例。
孔径内比例还要求形状可辨识。否则，完全重合的模板反复得到同一通量分配，会造成
精确测量的假象。请检查原拟合中各成分的标志。
自由通量碰到零边界、方向无法辨识或存在多个竞争极值时，对称局部误差和百分位
区间都可能失效。用独立的外层注入检验 bootstrap 覆盖率，见
[参数区间实验](../benchmarks/compare/photometric_intervals.py)。不同起点的散布
衡量优化器稳定性。后验采样还需明确先验和似然，并检查是否探索了不同的峰。

只为具有明确投影意义的量提供真值。`bar.flux` 是外推的投影成分通量。`Bar/T`
用模型总光度作分母，`aperture.Bar/T` 限于指定孔径。`disk.flux@r` 等带波段后缀
的量使用对应波段的单位。三维本征形状、投影光度形态、解析拟合成分和
[动力学成员身份](stellar_decomposition.zh-CN.md)回答不同的问题。

## 使用固定的相关高斯似然

`variance`、`covariance`、`noise_power` **三选一**，单位均为图像单位的平方。
标量或逐像素方差仍使用独立似然。三种输入都使默认目标变为高斯似然。
原有线性、asinh、原始泊松计数和直接残差目标仍可使用。计数似然要求独立原始计数。

- 小图有 `P` 个像素时，`covariance=C` 形状为 `(P,P)`，按行优先展平。
  用 `idx = np.flatnonzero(valid)` 和 `C[np.ix_(idx, idx)]` 提取有效像素的
  边缘协方差，再用 Cholesky 因子做三角求解。子矩阵须有限、对称、正定。
  有效像素最多 2,048 个。大图不要默认建立稠密探测器矩阵。
- 平稳且具有**周期边界**的噪声使用 `noise_power`，形状与完整图像相同。
  提供未经移位的 FFT 顺序下有限、严格为正、中心反演对称的特征值。
  常数 `s**2` 对应标准差为 `s` 的独立噪声。在其他视场测得的功率谱需要单独考虑
  窗函数和边界。PSF 仍使用包含视场外源像素的线性卷积。
- FFT 路径对缺失像素求使二次型最小的补全值，或在有效像素较少时直接分解边缘
  协方差。直接补零相当于对缺失像素施加条件。有效像素数与缺失像素数中较小者
  不得超过 2,048，超出时明确报错。[分块恒等式](adr/0091-photometric-calibration.zh-CN.md)
  同时给出有效像素的协方差对数行列式。自由度只计有效像素。
- 已扣除已知项的数据、所有模板、天光列和残差使用相同的固定白化算子。
  `band.noise` 记录方法、摘要、对数行列式和确定性探针求解误差。FFT 路径还记录
  `spectral_condition` 和 `refined`。有掩膜且谱条件数超过约 6.7 × 10⁷ 时，
  会再投影一次以减轻舍入误差。解读病态网格上的微小分数差之前请查看
  [条件数实验](../benchmarks/photometric_validation.zh-CN.md)。还需另行检查
  残差的相关结构。数值误差小无法验证噪声模型本身。

不同波段的 PSF 和协方差用映射传入。给定共用几何后假定波段相互独立。协方差
随模型变化时必须重新计算包含对数行列式的似然归一化项。本实现仅接受固定协方差。

## 在 Study 中重放

三项图像计算共用探测器时，将校准绑定到具名 `Pipeline`。下面假定输入为每像素的
投影恒星质量，坐标轴和两个角度的搜索沿用上例。将 `variance` 设为相应单位的平方，
替换 `observed_job`、`null_job` 和 `injected_job` 后在已登记的对象上运行。

```python
from pynbodyext.calculate import PhotometricCalibration, Pipeline

job = PhotometricCalibration(
    models, options=options, settings={"kind": "mass", "variance": variance},
    train=199, draws=100, seed=157,
)(Pipeline({"observed": observed_job, "null": null_job, "alternative": injected_job}))
table = db.study(objects=objects, calculations={"search": job}).run()
value = table.cell(objects[0], "search").value
print(value["fpr"], value["fits"]["bar72"].summary())
```

省略 `null` 时使用参考拟合的近似。另传 `validation_null` 可验收不同总体。
除 `observed` 外，输入均为探测器期望图。可存储计算使用具名方案，回调走直接
调用。保留含签名的输入以便重算。存储的拟合包含诊断元数据和模型图。
相同设置的独立噪声拟合保留原有配方键和 v1 波段字段，新旧版本可互读并复用。
含协方差诊断的结果需用支持新增波段元数据的版本读取。

`backend="projected_jacobian"` 为线性或高斯变量投影启用半解析导数，
沿用相同的约束和积分。默认 `auto` 保持原有行为。不同具名后端的计算签名互异。
选择前先看[计时与精度验证](../benchmarks/photometric_validation.zh-CN.md)。
