# 可视化模拟与数组

[English](README.md) · [包地图](../README.zh-CN.md) · [体渲染物理定义](../../docs/volume_rendering.zh-CN.md)

用 `from pynbodyext import viz` 导入。场景包装选定的数据源。传入测量值时立即计算，传入 Calculator 时生成可签名、可复用缓存、可重放的 Calculator。用 `scene.source` 访问底层对象。

用 `viz.stellar_overview(parts)` [比较恒星成分](../../docs/stellar_maps.zh-CN.md)。`viz.stellar_maps` 测量单个视角，`viz.stellar_panels` 共享色标，`viz.stellar_rgb` 叠色，`viz.stellar_joint` 展示轨道坐标。这些入口复用已有的成分分解结果。

用 `viz.orbit_panels` 比较[轨道叠加模型](../../docs/schwarzschild.zh-CN.md)、目标和残差。`viz.orbit_family_panels`、`viz.orbit_distribution` 和 `viz.orbit_sensitivity` 分别展示候选轨道族、质量分布与拟合敏感性。

处理粒子时，可用 `viz.particles` [逐粒子着色并叠加多个族](../../docs/particle_rendering.zh-CN.md)，或用 `viz.scene(gas).sph()` [测量有限的 SPH 视线](../../docs/sph_cameras.zh-CN.md)。另见[大规模预览](../../docs/particle_scaling.zh-CN.md)和[粒子运动与相机组](../../docs/particle_motion.zh-CN.md)。

通过[交互探索和相机回放](../../docs/interactive_observations.zh-CN.md)联动比较面密度图与速度图。另见 [SPH 抽样](../../docs/particle_previews.zh-CN.md)、[阈值表面](../../docs/threshold_surfaces.zh-CN.md)与[可选 GPU 效果](../../docs/preview_effects.zh-CN.md)。

图像、面板、瓦片预览和录制视图可以[共用一套配色](../../docs/plot_colors.zh-CN.md)。

只做[数值分析](../imaging/README.zh-CN.md)时，取 `obs.image(name).data` 即可。
相机接收 `(nx, ny)`，数组按 `[y, x]` 索引。[组合面板](../../docs/observation_panels.zh-CN.md)时，
把实测图像传给 `pynbodyext.plot.panels.draw`，或把观测结果传给 `viz.panels` 以保留相机。
`panel.inset` 可直接复用原像素。需要更密的采样时，先执行 `scene.observe(request.subview(roi, resolution=(nx, ny)))`。

## 观测笛卡尔数组

```python
import numpy as np
from pynbodyext import viz

z, y, x = np.indices((4, 6, 8))
volume = viz.grid(
    {"rho": 1.0 + z, "temp": 100.0 + 10.0 * x},
    axes=("z", "y", "x"),
    edges=(np.arange(5), np.arange(7), np.arange(9)),
    units={"rho": "Msol kpc^-3", "temp": "K"},
)
cam = viz.Camera((4, 3, 2), (0, 0, 1), (8, 6), 4, (8, 6))
tf = viz.TransferFunction().constant(color="steelblue", weight_field="rho",
                                     reference="2 Msol kpc^-3")
request = (viz.view(cam)
           .integral("rho", name="column")
           .mean("temp", weight="rho", name="temperature")
           .coverage("rho")
           .render(tf))
obs = viz.scene(volume).observe(request)
np.testing.assert_allclose(obs.image("column").data, 10.0)
rgb = obs.bands.to_rgb()
linear_frame = obs.to_frame()
```

裸长度以 kpc 为单位。边界向量按输入数组维度顺序排列，每一轴的边界数比采样数多一。单个未命名场称为 `values`。单位参数给裸数组标注单位，对有单位数组执行换算。适配器复制输入，将遮罩样本转为 NaN。二维图像用 `viz.image(array)`，默认行对应 y、列对应 x。按分箱顺序存储时传入 `axes=("x", "y")`。

相机穿过四个深度为 1 的单元，密度依次为 1、2、3、4。每个像素的柱密度是 10 Msol/kpc²。加权平均以密度乘路径长度为权重。`obs.image("rho_coverage")` 表示该场的有效路径比例。`obs.coverage` 和 `obs.transmittance` 描述可选的渲染结果。RGB 消光不影响科学投影。`obs.band("R")` 是线性通道，显示时再拉伸。`viz.View.from_dict(request.to_dict())` 可恢复相机、传递函数和观测设置。

使用 `viz.panels(obs, fields=["column", "R"])` 并排显示柱密度和线性波段。
`viz.partition` 和包含两种输出的分块窗口也支持同样的选择方式。
省略 `fields` 时优先显示科学地图，没有科学地图时显示波段。
同名时优先选择科学地图，可用 `obs.band("R")` 显式选取波段。

## 查询沿射线的分布

直接调用 `project` 也可用相同的统计名和别名。`integral`、`coverage`、极值和峰值深度拒绝显式权重。
三种网格都拒绝负输入权重，重建场仍可在单元内部穿零。相机分位数的 `icdf50` 与 `p50` 等价。
[粒子查询](../calculate/bins/README.zh-CN.md#比较加权分布)需显式使用 `icdf50` 才采用这一定义。

笛卡尔网格、Voronoi 网格和已测量的叶网格都支持 `View.query(*keys)`。每个查询键同时是输出名。下面沿用前面的四个等长单元。

```python
keys = ("rho.mean", "rho.disp", "rho.p16", "rho.p50", "rho.p84", "rho.rms", "rho.skewness")
maps = viz.scene(volume).observe(viz.view(cam).query(*keys))
width = maps.image("rho.p84").data - maps.image("rho.p16").data
np.testing.assert_allclose(maps.image("rho.p50").data, 2.0)
np.testing.assert_allclose(width, 3.0)

request = viz.view(cam).query("temp.disp@rho", "temp.p84.5@rho", "rho.peak_depth")
sigma = viz.scene(volume).observe(request).image("temp.disp@rho")
```

| 查询后缀 | 运算 |
| --- | --- |
| mean、disp 或 dispersion 或 std、variance、rms、skewness | 总体矩。偏度无量纲，方差为零时无定义。 |
| p0 到 p100、med 或 median | 累计光程分布的逆函数。支持小数百分位。 |
| weight_integral | 累计场值有限部分的有效权重。 |
| integral、coverage、min 或 minimum、max 或 maximum、peak_depth | 不带权重的沿程运算。 |

只有前三行接受 `@weight`。默认以物理长度为权，使用 `@rho` 时，每个常值段的权重为密度乘以段长。请提供有限、非负的权重。零权重没有贡献，分布没有有效支撑时返回 NaN。重建权重只在正值区间贡献。变换后请显式提供标量场。相机不会隐式映射粒子求和、变换流水线或自定义分箱统计量。原始场仍按字面名称读取。可用 `view.percentile("temp", 84.5, weight="rho", name="hot")` 自定义输出名。

第 q 百分位取累计权重达到 q% 时的最低场值。两端取正权支撑的边界。常值平台保留全部概率，均匀单元细分后结果保持不变。四个等长单元的场值依次为 1 至 4 时，相机中位数为 2。BinND 和 SPH 保留原有样本插值约定，同一查询键在不同几何上可以对应不同的采样和权重。

线性重建按限幅拐点和权重零点分段，相邻场值节点间的累计权重为二次函数。可选 C++ 扩展让同一场、同一权重的多个分位数共用端点排序。带权三阶矩采用三点高斯积分。重新编译扩展即可启用分位数加速，旧版本自动回退到 Python。

为 X 射线地图、叶网格沉积和传递函数提供带单位的整列数组。单独的带单位标量请先转换再组装。区域长度不能被掩码。比较图层时需要分别提供各图的宇宙学转换上下文。稀疏瓦片预览采用线性或对数色标时，自动色限在出现第一个可用范围后固定。跨文件比较可显式指定统一范围。

## 测量弥散并定位峰值

分片快照可使用 [AREPO 读取器](../../docs/arepo.zh-CN.md)。[气体运动学示例](../../examples/viz_arepo.py)会检查被排除的生成点能否影响相机视野。沿用上面的笛卡尔体，密度最高的单元位于深度 3 至 4 kpc 之间，中点距相机近端 3.5 kpc。

```python
from pynbody.array import SimArray

request = (viz.view(cam)
           .mean("temp", weight="rho")
           .std("temp", weight="rho")
           .weight_integral("temp", weight="rho")
           .peak_depth("rho"))
maps = viz.scene(volume).observe(request)
np.testing.assert_allclose(maps.image("temp_weight_integral").data, 10.0)
np.testing.assert_allclose(maps.image("rho_peak_depth").data, 3.5)
panels = viz.panels(maps, fields=["temp_mean", "rho_peak_depth"])
panels["temp_mean"].scalebar("2 kpc")

curve = viz.transfer_profile(
    tf, "rho", SimArray(np.linspace(0, 5, 101), "Msol kpc^-3"),
    length="500 pc", samples=1.0 + z, bins=10,
)
axes = curve.draw()
```

- `minimum`、`maximum` 和 `peak_depth` 使用有限样本。使用 `mesh.with_gradients("v", "rho", limit=True)` 时，极值包括单元界面两侧的单侧极限。最高值并列时选择最先经过的单元。深度从近端量至孤立峰或峰值平台中点，包含进入有限区域之前的距离。
- `variance` 和 `std` 使用光程权重，可再乘一个非负权重场。`weight_integral` 返回同一批有效样本的分母，单位是 kpc 乘权重单位。无有效样本时分母为零，统计矩未定义。重建场弥散包含单元内部的变化。计算在限幅拐点和权重零点之间逐段使用双点高斯积分。裁剪网格时还需保留足够的邻居用于梯度拟合。
- `viz.scene(tree)` 接受已经测量的 `LeafGrid`。每批相机投影和渲染共享有序穿越段。可选 C++ 扩展加速有限和周期叶网格遍历，升级后请重新构建。Python 遍历用于回退和 `viz.ray_profile`。测量改变后需重新创建场景。该适配器暂不支持直接绑定叶网格配方或分片写出。
- 观测系能量和光子面亮度见 [X 射线相机指南](../../docs/xray_maps.zh-CN.md)。
- 可[对照面板并联动射线](../../docs/observation_panels.zh-CN.md)，查看速度场、粒子和晕的位置。扫描传递函数时使用严格递增的物理量。若涉及多个场，在 `fixed` 中为其余每个场指定带相应单位的标量。裸样本沿用扫描单位。`log=True` 要求扫描坐标为正。RGB 发射系数和灰吸收系数均按每 kpc 给出。`rgb`、`transmittance` 和 `stellar_transmittance` 描述一段均匀介质的响应。可选直方图累计扫描范围内的计数或样本权重。

## 选择数据源

| 起点 | 入口 | 结果 |
| --- | --- | --- |
| 已选粒子 | `viz.scene(gas).grid(width="40 kpc", resolution=128, method="cic")` | 包含有限笛卡尔网格的场景 |
| 气体生成点 | `viz.scene(gas).voronoi(fields=("rho", "temp"))` | 首次观测时构建并复用空间索引的场景 |
| Voronoi 配方 | `viz.scene(viz.VoronoiMeasurement(("rho", "temp"))).observe(request)` | RenderPlan |
| Bin2D 或 Bin3D | `viz.scene(bins, key="mass.sum.density")` | 包含配方或实测场的场景 |
| 已存结果 | `viz.scene(db.fetch(ref))` | 与直接传入测量值相同的适配器 |

先选定粒子族和坐标系。网格默认以原点为中心。NGP、CIC 和 SPH 沉积沿用已有 Bin3D 查询（`"ngp"`、`"cic"`、`"sph"`）。无权重时得到沉积总和除以单元体积，指定 `weight_field` 时得到加权均值。SPH 可指定 `smooth_field`。周期沉积后的相机计算范围仍有限。周期 Voronoi 几何需显式给出 `boxsize`。修改生成点数据后请重建场景。

## 组合测量和后处理

```python
from pynbodyext.calculate import Bin1D, Bin2D, Bin3D

axes = [Bin1D(k, "0 kpc", f"{n} kpc", n) for k, n in zip("xyz", (8, 6, 4))]
plane = viz.image(Bin2D(*axes[:2]), key="mass.sum.density")
cube = Bin3D(*axes)
density = viz.grid(cube[cube.queries.deposit("mass", method="cic").density])
plan = viz.scene(density.smooth("0.4 kpc")).observe(viz.view(cam).integral(name="column"))
statistic = plan.image("column").psf(fwhm="0.5 kpc").gini()
```

这里 `plane` 是 ImagePlan，`density` 是 VolumePlan。用 `statistic(gas)` 计算整条链，`plan.run(gas)` 返回 Result。含渲染的请求生成 RenderPlan，求值同样得到 Observation。`plan.image(name)` 与 `plan.band(name)` 都能接 ImagePost。对实测体直接调用 `scene.render(cam, tf)` 得到 RenderResult。时间演化继续使用已有的 CameraPath、EvolutionFrame 和 VolumeSequence。

用 `viz.image(source, key="R")` 可以从渲染帧、观测结果或渲染计划中选择线性波段。自定义波段请使用配置时的名称。对计划选图会返回 ImagePlan，求值时才读取数据。科学图与波段同名时，`key=` 优先选择科学图。要明确选择波段，请调用 `obs.band("R")` 或 `plan.band("R")`。渲染或观测时可在实测场景上指定 `batch_size`，配方自动分批。

按网格单元切片可用 `viz.scene(density).slice("z", 1)`。叠加恒星发射时，用 `viz.scene(viz.JointScene(gas_volume, stars))` 包装已经测量的 VolumeData 或 VoronoiVolume 和 StellarLayer。恒星参与渲染，标量投影只测量气体。CameraPath 与 VolumeSequence 使用同一套实测数据的 `Renderable` 协议。EvolutionFrame 保留物理时间和混合比例，帧间淡化仅供显示。

完整流程见 [AGORA 示例](../../examples/viz_observation.py)，包括真实 Voronoi 生成点、速度传递函数、两条 ImagePost 配方与只读重放。

## 共用射线与相机时间调度

`viz.scene(volume).observe(request, batch_size=1024)` 每批最多处理 1,024 条射线，默认 4,096 条。多张科学图和 RGB 共用每批有序穿胞结果。C++ 内核同时累计常量场的积分、均值和覆盖率，NumPy 回退路径使用相同的几何。对于重建的 Voronoi 场，科学图沿用分段精确积分，传递函数沿用中点采样。气体消光和恒星发射只影响渲染。绑定计算器时自动分批，原有 View 签名保持不变。

[移动相机示例](../../examples/viz_timeline.py) 无需模拟文件。要在多个快照上使用前文的相机和观测请求，准备三个无参数加载器，分别返回在同一物理坐标系下含 `rho` 和 `temp` 的实测场景。数据库打开期间，加载器可以返回 `viz.scene(viz.load(db, ref))`。每个加载器应分别绑定对应的固定版本引用。

```python
from pynbody.array import SimArray
from pynbodyext import viz

request = viz.view(cam).integral("rho", name="column").render(tf)
series = viz.VolumeSequence.from_times(
    SimArray([0, 40, 100], "Myr"), [load_early, load_middle, load_late]
)
path = viz.CameraPath.orbit(cam, 5, axis=(1, 0, 0), sweep=82, endpoint=True)
movie = series.timeline(path, times=SimArray([0, 20, 40, 70, 100], "Myr"))

for sample, obs in viz.observe_timeline(movie, request, batch_size=1024):
    print(sample.time, sample.source_indices, obs.image("column").units)

for frame in movie.render(tf):
    rgb = frame.to_rgb(white=3, softening=0.03)
    print(frame.time, frame.is_snapshot, frame.fraction)
```

这个例子在 0、40、100 Myr 得到三次物理测量，并输出五帧展示图。第一段循环只替换 View 模板的相机，在准确命中快照的时刻观测。第二段循环用同一位姿和传递函数分别渲染相邻两个体，再混合线性图像。两段循环独立执行。只需要准确快照时，可直接显示第一段产生的 `obs.to_frame()`。

- 每个输出时刻对应一个相机位姿。省略 `times` 时每个快照对应一个位姿。用 `dissolve_frames=len(path)` 等间隔采样。显式时刻必须严格递增且在快照覆盖区间内，裸数按 Gyr 处理。不会隐式插值相机。
- 遍历 `movie` 得到 CameraSample，无须打开体数据。`movie.snapshots()` 只加载准确命中的快照。等间距调度可能错过中间快照，需要测量的时刻请显式纳入。混合帧不提供中间时刻的物理测量。
- 使用加载器时，移动视角最多同时保留两个参与计算的场景。固定相机和传递函数时可复用线性图像。用 `movie.render(lambda sample: tf)` 设置逐帧传递函数，同一帧的两侧只调用一次回调。[View.vector](../../docs/vector_views.zh-CN.md) 会按每个视角投影分量。预先投影的标量和依赖方向的传递函数输入仍需随视角重新计算。
- `series.render(path, tf, times=...)` 可直接逐帧输出。`series.render(cam, tf)` 固定相机，`path.render(scene, tf)` 固定体数据。CameraPath 与 EvolutionFrame 保持原有存储格式，重放时请另存固定版本的输入列表。

## 相机关键帧与星系跟拍

```python
from pynbody.array import SimArray
from pynbodyext import viz

wide = viz.Camera((0, 0, 0), (0, 0, 1), 30, 20, 512)
close = viz.Camera((4, 1, 0), (0, -1, 1), 8, 12, 512)
ticks = SimArray([0, 25, 50, 75, 100], "Myr")
path = viz.CameraPath.keyframes(
    [wide, close], key_times=SimArray([0, 100], "Myr"), times=ticks, easing="smooth"
)
```

若体数据时间范围覆盖上述区间，可用 `series.timeline(path, times=ticks)` 同步播放。也可以传入按时间递增的 `(time, camera)` 序列，用 `frames=120` 等时采样。各帧需保持投影类型和分辨率一致。位置、镜头角度或宽度、深度共用缓动进度，姿态沿含滚转角的最短旋转插值。恰好命中关键帧时保留原相机。缓动支持 `linear`、`smooth` 和 `quadratic_inout`。带单位的时间向量请直接传入 `key_times`，避免迭代时丢失单位。若每个关键帧已对准各自的目标，可传入 `targets`。也可用 `CameraPath.look_at(template, observers, targets)` 构造这些姿态，避免越过极点时画面翻转。

[跟拍示例](../../examples/viz_tracking.py) 在分支 Study 中用 `CenPos` 测中心，用 Bin3D 测量密度并平滑。给定打开的数据库、收集到的表和按快照编号索引的物理时刻，可以直接重放已固定版本的结果。

```python
track = viz.GalaxyTrack.from_study(
    table, center="center", times=times_by_snapshot, volume="density"
)
for part in track.segments():
    movie = part.timeline(close, db=db)
    for pose, observation in viz.observe_timeline(movie, viz.view(close).integral()):
        print(pose.time, observation.image("values").units)
```

- `GalaxyTrack.from_sublink(tree, (99, 7), centers=centers, times=times_by_snapshot)` 沿主分支追踪。`centers` 为以 **(快照编号, SubfindID)** 为键的映射或回调。`GalaxyTrack.from_particles(trajectories, 42, times=times_by_snapshot)` 按精确粒子 ID 追踪单个示踪粒子。粒子可能离开星系。
- `track.timeline(close, sources)` 接收快照编号到实测场景或无参加载器的映射。使用已固定版本的引用时传入 `db=db`。直接传入 Study 会收集已有结果，可能先解码数据。播放时按需读取指定版本的体。重放需要保留数据库、文件、输入身份和物理时刻。
- 坐标默认用物理 kpc，时间默认用 Gyr，按快照编号递增。用时间向量的元素构造字典前，先换算为 Gyr。逐项索引 SimArray 可能丢失单位。用 `track.reasons` 检查目标缺失原因。`segments(max_snapshot_gap=1)` 还会在快照编号不连续处切段。中心缺失时不会外推。显式给定恒定 `boxsize` 时按各轴最短位移展开周期轨迹，前提是相邻采样间各轴运动小于半个盒长，同时使用对应的周期场景或重新配准后的坐标。
- `track.path(close, frames=120)` 只采样相机姿态。默认将目标放在景深中点。径向相机可指定 `offset=(0, -6, 2), look_at=True`，确保距离落在径向观测区间内。`track.timeline(..., dissolve_frames=120)` 生成展示序列。提取科学图时，应显式包含所需的每个实测时刻。

## 探测器分片与网格诊断

假设实测体 `gas` 含有 `rho` 场，观测者与体数据使用相同坐标系。下例先写两块并关闭文件，再续写其余十四块。

```python
sky = viz.Camera.panorama((0, 0, 0), (0, 0, 1), 20, (1024, 512))
lens = viz.Camera.fisheye((0, 0, 0), (0, 0, 1), 20, 512, fov=180)
request = viz.view(sky).integral("rho").coverage("rho")
job = viz.write_tiles("sky.h5", gas, request, tile_shape=(128, 256), max_tiles=2)
print(job.completed, job.total)
job = viz.write_tiles("sky.h5", gas, request, tile_shape=(128, 256), resume=True)
result = viz.read_tiles(job.path)
column = result.image("rho")
profile = viz.ray_profile(gas, sky, pixel=(512, 256), fields=["rho"])
plane = viz.mesh_slice(gas, sky, field="rho", depth="10 kpc")
```

`resolution`、`pixel`、`valid_pixels` 和径向相机的 `solid_angle` 按 (x, y) 排列。图像数组和 `tile_shape` 按 (行, 列) 排列，图像配合 `sky.solid_angle.T` 使用。全景覆盖 4π sr。等立体角鱼眼的 180° 和 360° 分别覆盖半球和全天。与孔径相交的圆缘像素按实际覆盖立体角计权，每个像素取一条内部射线。圆外像素覆盖率和 RGB 为零，透射率为一，科学量为 NaN。直接使用射线时请应用 `valid_pixels` 掩码。

可信文件只允许一个写入器，新任务需使用新路径。续写时校验 View、分片布局和数据源内容摘要，包含拟合梯度和恒星。每次调用需扫描一次输入数组。分片限制探测器内存占用，保留完整数据源和空间索引。恒星先进行全局投影，再分配到各片。每片在写入并刷新后才标为完成。支持有序中断和可读的部分文件，无法保证修复损坏的 HDF5 文件。`viz.HDF5Storage(job.path.parent).read(job.as_ref())` 校验完成文件并返回同一份 Observation。生成引用后应保持该文件不变。

`profile` 给出单条射线的入点、出点、长度、中点深度、采样值和原始单元值。深度从近端起算。`plane.overlay(rgb, alpha=0.6)` 在同几何的显示图副本上叠加采样单元边界。可以比较 `method="cell"`、`"reconstructed"` 和仅用于 Voronoi 的 `"idw"`。IDW 对邻近生成点做反距离加权，保持常数场，但可能使线性场和积分质量出现偏差。定量投影仍使用原始观测。

### 浏览已完成的地图

```python
cut = viz.read_tiles(job.path, fields=["rho"], region=(slice(80, 240), slice(96, 416)))
assert cut.pixel(2, 3) == (98, 83)
browser = viz.TileBrowser(job.path, "rho", max_side=512, cmap="magma")
browser.ax.figure.colorbar(browser.artist, ax=browser.ax)
```

区域切片按行、列排列。省略所有选项会读取原始 Observation。用 `fields` 选取地图，用 `bands` 选取线性波段。TileWindow 保留完整相机。第零级给出准确像素。第 *n* 级在边长为 2ⁿ 像素的每个块中取左下角样本，末尾的块可能缩短。预览可能漏掉狭窄峰值，定量测量前请读回第零级。

使用 Matplotlib 交互后端并保留 `browser` 对象。可在光标处滚轮缩放或调整坐标轴范围。浏览器沿用初始色标，也可通过 `vmin` 和 `vmax` 显式指定。`browser.window` 保存当前预览。结束时调用 `browser.disconnect()`。浏览期间应保持文件不变。每次读取会校验分片完成状态，仅读取所选图像数据。HDF5 仍可能解码完整存储块。

## 自然邻居与 DTFE

检查局部标量或密度估计时可直接点采样。定量绘制质量密度时，请提供各生成点的质量并构建守恒笛卡尔网格。下例观测完整周期盒。柱密度乘像素面积求和后，得到以太阳质量为单位的输入总质量。

```python
import numpy as np
from pynbody.array import SimArray
from pynbodyext import viz

sites = np.random.default_rng(14).random((48, 3)) * [4, 3, 2]
gas = viz.VoronoiData.from_fields(
    sites, boxsize=(4, 3, 2),
    mass=SimArray(np.arange(1, 49), "Msol"),
    temp=SimArray(80 + 5 * sites[:, 1], "K"),
)
scene = viz.scene(gas)
cam = viz.Camera((2, 1.5, 1), (0, 0, 1), (4, 3), 2, (16, 12))
for method in ("natural_neighbor", "dtfe"):
    model = scene.interpolate(method=method, mass="mass")
    print(model.sample([[0, 1, 1], [4, 1, 1]]))
    plane = viz.mesh_slice(model, cam)
    cube = viz.resample(model, resolution=(16, 12, 8), name="rho")
    obs = viz.scene(cube).observe(viz.view(cam).integral("rho"))
    column = obs.image("rho")
    np.testing.assert_allclose(column.data.sum() * (4 / 16) * (3 / 12), 1176)
```

两次查询相差一个周期，密度相同。切片展示点估计，轮廓沿用原始 Voronoi 生成点的标签。投影图使用离散重映射得到的体素平均密度。两者的区别见 [AGORA 对照示例](../../examples/viz_interpolation.py)。

| 输入 | 含义 |
| --- | --- |
| `field="temp"` | 在生成点上插值给定标量。默认字段为 `rho`。正权重对应的值缺失时，采样值也缺失。 |
| `mass="mass"` | 由各点的非负质量推导密度。无单位数值按太阳质量处理，结果单位为 Msol kpc⁻³。field 和 mass 二选一。 |
| `method="natural_neighbor"` | Sibson 权重来自插入查询点后，各原单元让出的体积。有限盒需传入以 kpc 表示的 `bounds=(lower_xyz, upper_xyz)`。靠壁裁切可能影响仿射场精度。由质量估计密度时，使用原始裁切单元或周期 Voronoi 单元的体积。 |
| `method="dtfe"` | 在 Delaunay 四面体中线性插值。各点有效体积为其相邻四面体体积之和的四分之一。由质量构造的连续密度场积分等于输入总质量。有限凸包外点采样为 NaN。无需传入 bounds。 |
| 源数据的 `boxsize` | 显式声明三轴周期性，传入标量或 xyz 三个盒长。周期镜像的贡献归回原生成点。 |

`model.site_volumes` 和 `model.site_values` 分别给出有效体积和顶点值。`model.sample(xyz)` 接收最后一维为 3 的物理位置数组。插值直接使用生成点上的值，不会叠加已有梯度。一个模型可以重复用于不同切片和网格。JointScene 仅提供气体部分，渲染时可将恒星层重新绑定到新网格。

### 守恒输出

`viz.resample` 可直接接收已构建的模型，也可传入数据源和插值参数。用分辨率或 xyz 顺序的三组物理边界定义网格。返回普通 VolumeData，默认列名为 `values`。质量输入默认启用守恒。对每个源点，先计算它在各体素中心的插值权重与体素体积的乘积，再按这个源点自身的总和归一化，最后分配它的质量。所有体素中心都没采到的源点，其质量落入所在体素。空体素的密度为零。应提高网格分辨率检查局部收敛情况，尤其要留意有限凸包附近。算法会复核总质量，数值范围不足时明确报错。

守恒网格需在每个周期轴覆盖完整一周，或覆盖整个有限 Sibson 盒或 DTFE 凸包。支持平移周期原点和非均匀体素。若需裁切，可先在全域守恒重映射后读取局部区域，或用 `conservative=False` 选择不保证质量守恒的体素中心采样。任意相机视野和像素中心采样都可能改变面积积分。上例的正交像素与网格对齐。

```python
measurement = viz.VoronoiMeasurement(("mass", "temp"), boxsize=(4, 3, 2))
dtfe_plan = viz.resample(measurement, method="dtfe", mass="mass", resolution=(16, 12, 8))
column_plan = dtfe_plan.smooth("100 pc").project(cam)
temp = viz.interpolate(gas, method="natural_neighbor", field="temp")
temperature_map = viz.mesh_slice(temp, cam).image
```

对坐标系和盒长相符的气体选择运行配方。插值设置进入 Calculator 签名，返回 VolumePlan。可继续使用 VolumePost、ImagePost、View 和 Database。保存体数据即可，无需序列化运行时几何结构。

多次采样时可构造一次插值器，再交给 `sample`、`mesh_slice` 和 `resample` 复用。大型周期 DTFE 网格按空间分块构建。每块需引入足够的邻近镜像，以补全各顶点所连的四面体。C++ 定位器保存紧凑的镜像索引，查询时还原角点。生成元和最终网格仍驻留内存。稀疏区域或难以确定剖分的几何可能需要更大的邻域，或触发几何错误。

Sibson 插值对高连接度邻域和共线点的离轴查询都按三维重叠体积计算。只有一个坐标变化时，C++ 可直接裁切条带。这种共线分布可通过横向镜像构建周期 DTFE。在有限盒中，共线点无法构成三维凸包，可改用指定边界的自然邻居插值。Sibson 参考实现适合小规模核验。见[规模基准](../../benchmarks/compare/viz_mesh_scaling.py)。

### 复用网格并分块写入多物理量

沿用上面的实测场景。改用 `method="dtfe"` 就可以复用 Delaunay 剖分及定位树。两种方法都让所选各列在每批查询中共用一套稀疏权重。

```python
index = scene.prepare_mesh(method="natural_neighbor")
model = index.interpolate(fields={"T": "temp"}, masses={"rho": "mass"})
samples = model.sample([[0, 1, 1], [4, 1, 1]])
slices = viz.mesh_slices(model, cam)
cube = viz.resample(model, resolution=(16, 12, 8))

store = viz.HDF5Storage("grids")
ref = store.write_grid(model, resolution=(32, 24, 16), block_shape=(8, 8, 8))
crop = store.read(ref, fields=["rho"], region=(slice(0, 4), slice(4, 8), slice(0, 2)))
```

映射的键是输出名，值是输入名。保留原名时也可传入名称列表。`fields` 中的标量在中心点采样，分别保留单位和缺失值。`masses` 中每一列均输出密度，默认对网格做守恒重映射。单独取 `model["T"]` 仍复用原几何。将相同的选列参数传给 `viz.resample(measurement, ...)` 可生成可重放的 VolumePlan，继续接体后处理和 Database 测量。

跨调用保留场景或 `viz.prepare_mesh(gas, method="dtfe")` 的返回值。仅当生成元不变且顺序相同时才用 `index.with_fields(temp=new_temperature)` 绑定新数组。位置、顺序或盒子变化后需重新构网。首次准备周期 DTFE 时可传入 `workers=4`，并行处理的各块都需要独立工作内存，默认使用一个工作线程。

对实测输入，`viz.write_grid(path, model, ...)` 在指定路径创建新文件。上例的存储方法会自动选择文件名。两者均返回 ExternalFileRef。xyz 块大小限制输出缓冲区，`batch_size` 限制每批查询点数。守恒写入先在全域累积各源点的支撑，再逐块填充，发布前核对每列总质量。默认将稀疏权重缓存在输出目录的临时文件中。可预留额外磁盘空间，或设 `cache_weights=False` 在第二遍重新计算。源网格、物理量列、坐标轴和逐源累积量仍驻留内存。局部读取返回有限区域。

## 存储大数组

沿用前面组合示例的 CIC 配方 `density`、`plan` 和相机 `cam`。将 `snapshot_gas` 设为从快照加载、身份可追溯的气体粒子。请根据快照调整边界和相机坐标。输入身份和检索方法见[数据库指南](../database/README.zh-CN.md)。

```python
from pynbodyext import Database

storage = viz.HDF5Storage("products", threshold_bytes=0)
with Database("analysis.sqlite", codec=storage) as db:
    ref = density.run(snapshot_gas).save(db, name="density")
    plan.run(snapshot_gas).save(db, name="projection")

with Database("analysis.sqlite", read_only=True, codec=storage) as db:
    print(db.describe(ref)["viz"]["fields"])
    for hit in db.observations.filter(field="column", method="cic"):
        print(hit.snapshot, hit.ref, hit.output_path)
    crop = viz.load(db, ref, fields=["values"],
                    region=(slice(1, 4), slice(None), slice(None)))
    again = viz.scene(db.fetch(ref)).project(cam)
```

默认仍为内联存储。启用 HDF5Storage 后，默认从 64 MiB 起外置支持的结果。本例将阈值设为零，小产品也会写入文件。无需 SQL 时可直接用 `storage.write(volume)` 和 `storage.read(ref)`。数值数组每一维提供一个步长为一的正向切片，笛卡尔体还可以选字段并保留裁剪后的边界。裁剪后取消周期性。普通图像、Voronoi 产品和非分片观测完整读取。已完成的分片观测可按字段和区域返回 TileWindow。

检索使用新保存或恢复的结果摘要，也覆盖 Pipeline 的具名输出。用 `viz.load(db, hit)` 读取命中的输出，用 `db.fetch(hit.ref)` 读取所属的完整结果。对于 Pipeline 中外置的叶节点，`viz.load(db, hit, region=...)` 从固定版本解析输出路径，跳过其他文件。`db.describe` 不需要访问外部文件。历史结果请保留固定版本引用。

用 `record = db.fetch(hit.ref)` 可以取回签名，读取时不会调用计算器构造函数。对可信配方，从 `pynbodyext.calculate` 导入 CalculatorBase，再显式调用 `CalculatorBase.from_signature(record.provenance.calculator_signature_text)` 复原。准备换相机时，单独保存原始体数据，之后调用 `viz.scene(viz.load(db, volume_hit)).observe(new_view)`。只调整显示设置时可直接使用已保存的线性波段。

使用可信专用目录。每次保存都新建文件，备份数据库时一并备份各版本文件，重开时使用相同绝对目录。保存失败或移除记录后可能留下文件，程序不会自动删除。读取时校验大小及 SHA-256，局部读取也会完整扫描文件。对于可信且不可变的文件，`verify_checksum=False` 可跳过扫描，此时无法检测大小相同的改动。数组和场景操作无需安装 SQLAlchemy。
