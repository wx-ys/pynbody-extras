# 可视化模拟与数组

[English](README.md) · [包地图](../README.zh-CN.md) · [体渲染物理定义](../../docs/volume_rendering.zh-CN.md)

用 `from pynbodyext import viz` 导入。场景包装选定的数据源。传入测量值时立即计算，传入 Calculator 时生成可签名、可复用缓存、可重放的 Calculator。用 `scene.source` 访问底层对象。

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

按网格单元切片可用 `viz.scene(density).slice("z", 1)`。叠加恒星发射时，用 `viz.scene(viz.JointScene(gas_volume, stars))` 包装已经测量的 VolumeData 或 VoronoiVolume 和 StellarLayer。恒星参与渲染，标量投影只测量气体。CameraPath 与 VolumeSequence 使用同一套实测数据的 `Renderable` 协议。EvolutionFrame 保留物理时间和混合比例，帧间淡化仅供显示。

完整流程见 [AGORA 示例](../../examples/viz_observation.py)，包括真实 Voronoi 生成点、速度传递函数、两条 ImagePost 配方与只读重放。

## 共用射线与相机时间调度

`viz.scene(volume).observe(request, batch_size=1024)` 每批最多处理 1,024 条射线，默认 4,096 条。多张科学图和 RGB 共用每批有序穿胞结果。C++ 内核同时累计常量场的积分、均值和覆盖率，NumPy 回退路径使用相同的几何。对于重建的 Voronoi 场，科学图沿用分段精确积分，传递函数沿用中点采样。气体消光和恒星发射只影响渲染。绑定计算器时自动分批，原有 View 签名保持不变。

[移动相机示例](../../examples/viz_timeline.py) 无需模拟文件。要在多个快照上使用前文的相机和观测请求，准备三个无参数加载器，分别返回在同一物理坐标系下含 `rho` 和 `temp` 的实测场景。数据库打开期间，加载器可以返回 `viz.scene(viz.load(db, ref))`。每个加载器应分别绑定对应的固定版本引用。

```python
from pynbody.array import SimArray
from pynbodyext import viz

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
- 使用加载器时，移动视角最多同时保留两个参与计算的场景。固定相机和传递函数时可复用线性图像。用 `movie.render(lambda sample: tf)` 设置逐帧传递函数，同一帧的两侧只调用一次回调。视向速度等依赖相机方向的场要随视角重新计算。
- `series.render(path, tf, times=...)` 可直接逐帧输出。`series.render(cam, tf)` 固定相机，`path.render(scene, tf)` 固定体数据。CameraPath 与 EvolutionFrame 保持原有存储格式，重放时请另存固定版本的输入列表。

## 存储大数组

选用身份可追溯的输入，例如从快照加载的气体粒子。请根据快照调整边界和相机坐标。输入身份和检索方法见[数据库指南](../database/README.zh-CN.md)。

```python
from pynbodyext import Database

storage = viz.HDF5Storage("products", threshold_bytes=0)
with Database("analysis.sqlite", codec=storage) as db:
    ref = density.run(gas).save(db, name="density")
    plan.run(gas).save(db, name="projection")

with Database("analysis.sqlite", read_only=True, codec=storage) as db:
    print(db.describe(ref)["viz"]["fields"])
    for hit in db.observations.filter(field="column", method="cic"):
        print(hit.snapshot, hit.ref, hit.output_path)
    crop = viz.load(db, ref, fields=["values"],
                    region=(slice(1, 4), slice(None), slice(None)))
    again = viz.scene(db.fetch(ref)).project(cam)
```

默认仍为内联存储。启用 HDF5Storage 后，默认从 64 MiB 起外置支持的结果。本例将阈值设为零，小产品也会写入文件。无需 SQL 时可直接用 `storage.write(volume)` 和 `storage.read(ref)`。数值数组每一维提供一个步长为一的正向切片，笛卡尔体还可以选字段并保留裁剪后的边界。裁剪后取消周期性。图像、Voronoi 和观测产品目前完整读取。

检索使用新保存或恢复的结果摘要，也覆盖 Pipeline 的具名输出。用 `viz.load(db, hit)` 读取命中的输出，用 `db.fetch(hit.ref)` 读取所属的完整结果。对于 Pipeline 中外置的叶节点，`viz.load(db, hit, region=...)` 从固定版本解析输出路径，跳过其他文件。`db.describe` 不需要访问外部文件。历史结果请保留固定版本引用。

用 `record = db.fetch(hit.ref)` 可以取回签名，读取时不会调用计算器构造函数。对可信配方，从 `pynbodyext.calculate` 导入 CalculatorBase，再显式调用 `CalculatorBase.from_signature(record.provenance.calculator_signature_text)` 复原。准备换相机时，单独保存原始体数据，之后调用 `viz.scene(viz.load(db, volume_hit)).observe(new_view)`。只调整显示设置时可直接使用已保存的线性波段。

使用可信专用目录。每次保存都新建文件，备份数据库时一并备份各版本文件，重开时使用相同绝对目录。保存失败或移除记录后可能留下文件，程序不会自动删除。读取时校验大小及 SHA-256，局部读取也会完整扫描文件。对于可信且不可变的文件，`verify_checksum=False` 可跳过扫描，此时无法检测大小相同的改动。数组和场景操作无需安装 SQLAlchemy。
