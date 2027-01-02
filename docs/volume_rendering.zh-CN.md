# 从气体单元到科学投影和彩色图像

[English](volume_rendering.md) · [分箱](../pynbodyext/calculate/bins/README.zh-CN.md) · [网格](grids_and_lightcones.zh-CN.md) · [示例](../examples/render_volume.py)

## 对比同一个星系的两张图

准备好 pynbody 的 AREPO 测试快照后，在仓库根目录运行以下命令。
示例读取本地快照，生成 PNG 文件。每组对比使用不同的输出路径。

```sh
uv run --no-sync python examples/render_volume.py --output agora-volume.png
uv run --no-sync python examples/render_volume.py --tau10 0 --output agora-transparent.png
uv run --no-sync python examples/render_volume.py --inclination 83 --output agora-edge.png
```

[示例](../examples/render_volume.py)以气体引力势最低点为中心，扣除 10 kpc 内按质量加权的系统速度，
同步旋转位置和速度。选取中心位于 36 × 24 × 36 kpc 盒子内的气体单元，用云团入格法（CIC）
将质量和按质量加权的速度沉积到 240 × 160 × 48 的网格。原快照保持不变。
视线与模拟 z 轴的默认夹角为 57 度。笛卡尔网格只近似表示气体分布，未重建原始 AREPO Voronoi 面。

```python
from pathlib import Path
from examples.render_volume import build_scene, velocity_transfer
from pynbodyext.imaging.volume import Camera

scene, camera, mass = build_scene(Path("testdata/arepo/agora_100.hdf5"))
surface = scene.project(camera, field="density")
frame = scene.render(camera, velocity_transfer(0.45))
print(surface.units, frame.rgb.shape, frame.coverage.min())
frame.draw(white=5, softening=0.03)
```

左图沿网格 z 轴积分密度。这个视角下，每个像素对应一个网格面，将面密度乘以像素面积再求和，
可以还原选区气体质量。斜投影只在像素中心采样，需要另做分辨率收敛检查。
右图使用中心为 −160、0、+160 km/s 的三个高斯窗，标准差均为 82 km/s。正速度表示远离观测者。
示例将每平方秒差距 10 个太阳质量的气体对应的展示光深设为 0.45。
每个单元只使用一个平均速度。若需要分速度通道的谱，请使用 PPVCube。

## 从测量结果或配方开始

假定气体选区已居中，速度已转换到星系静止系。在这个视角下，沿 z 轴正向的速度表示远离观测者。

```python
from pynbodyext.calculate import Bin1D, VolumeData
from pynbodyext.imaging.volume import Camera, TransferFunction

x, y, z = [Bin1D(k, "-12 kpc", "12 kpc", 64) for k in "xyz"]
cube = x @ y @ z
rho = cube.queries.deposit("mass", method="cic").density
vz = cube.queries.deposit("vz", method="cic", weight_field="mass").values

single = cube[rho].volume(gas)
view = Camera([0, 0, 0], [0, 0, 1], 24, 24, 64)
column = single.project(view)
measured = cube(gas)
named = VolumeData.from_fields(density=measured[rho], vz=measured[vz])
mean = named.project(view, field="vz", statistic="mean", weight_field="density")

layer = TransferFunction().gaussian(
    "vz", center="-160 km s^-1", sigma="82 km s^-1", color="royalblue",
    weight_field="density", reference="1e7 Msol kpc^-3",
)
transfer = layer.opacity("density", reference="1e7 Msol kpc^-3", strength=0.45)
blue = named.render(view, transfer, batch_size=512)
```

`measured[rho].volume` 和 `cube[rho].volume(gas)` 均返回独立于快照的 VolumeData，
主场保存在 `["values"]`。第二种写法将可回放的 Post 绑定到配方，结果可以用可移植的 ValueCodec 保存。
用 `single.with_field("vz", measured[vz])` 追加场，也可用 `VolumeData.from_fields` 为每个输入命名。
结束粒子访问前应选好所需的列并归档。切换视角时，仅复用物理定义仍适用的场。
如果按视向速度选窗，请先将速度投影到新的视线方向。

体数据需要完整、连续的笛卡尔坐标轴，各轴可任意排列。各场的物理边界与边界标志必须匹配。
场保留原来的物理意义，质量求和列的单位依然是质量。计算柱密度时应输入体密度。
默认按有限盒子裁剪射线。需要周期重复时，显式使用 `from_fields(periodic=True, ...)`。
粒子沉积和射线追踪分别指定周期性。

## 衔接 Bin2D、Bin3D 和 ImagePost

要直接测一张图，可以使用二维分箱。要改变观察方向、积分深度或吸收层次序，可以先测三维密度。
下面假设 `gas` 已限制在以原点为中心、边长 24 kpc 的立方体内。正交相机的每个像素对应一个网格面，
深度覆盖整个 z 轴。

```python
from pynbodyext.calculate import Bin1D, Bin2D, Bin3D, CalculatorBase
from pynbodyext.properties import OffAxisProjection

x, y, z = (Bin1D(axis, "-12 kpc", "12 kpc", n)
           for axis, n in zip("xyz", (96, 64, 48), strict=True))
direct = Bin2D(x, y)["mass.sum.density"].image
volume = Bin3D(x, y, z)["mass.sum.density"].volume
projected = OffAxisProjection(
    center=(0, 0, 0), normal=(0, 0, 1), width=24, depth=24,
    resolution=(96, 64), source=volume,
).image("integral")
plan = projected.post.gini()
replay = CalculatorBase.from_key(plan.signature_key)
print(direct(gas).shape, projected(gas).shape, replay(gas))
```

两条配方都生成形状为 (64, 96) 的 `ImageData`。粒子选区相同、边界对齐时，有粒子的柱在统一单位后应给出相同的面密度。
二维分箱会包含输入粒子的全部深度，需要先做相同的深度筛选。相机横纵坐标相对于相机中心，直接分箱保留输入坐标。
斜射线、截断单元和不同的沉积方法都可能改变图像。笛卡尔轴显式指定的 `edges`、`lows` 和 `highs`
数组必须使用位置场的当前单位。`"-12 kpc"` 等标量范围会自动换算。
若需用 `signature_key` 回放均匀网格，请像上例一样指定范围和箱数。
[签名编码器](../pynbodyext/calculate/result/signature.py)默认内联不超过 128 字节的数组。
更大的显式边界数组只保留摘要，无法据此重建边界。已测得的体数据和图像仍可用可移植的
ValueCodec 保存。

| 起点 | 结果与复用 |
| --- | --- |
| 上例中的 `direct` 或 `projected` | 图像配方。求值前可继续接 `.psf(fwhm="1 kpc").post.gini()`。 |
| `volume(gas)` | 可移植的笛卡尔 `VolumeData`。在这个值上调用 `.project(camera)` 得标量图，调用 `.render(camera, transfer)` 得彩色帧。 |
| `VoronoiVolume.from_gas(gas, "rho")` | 内存中的生成点索引。可直接使用 `.project(camera, field="rho")`，单独保存投影图。 |
| 两类投影产生的标量图 | 导入 `pynbodyext.calculate` 后均可使用 `image.post.gini()` 或注册的 `ImagePost`。单独使用绘图包时可调用 `image.gini()`。 |
| `RenderResult` | 线性 RGB、气体透射率和覆盖率。展示拉伸与标量测量分开处理。 |

[集成测试](../tests/test_volume_bin_integration.py)覆盖非方形网格、轴重排、可移植存储及两种导入顺序。

## 在显示前组合物理测量

沿用上一节的 `volume` 配方。`VolumePlan` 将 `VolumePost` 绑定到笛卡尔网格。
平滑和求导只替换选中的标量列。切片和投影与 `Bin2D(...)[key].image` 一样返回
`ImagePlan`。在已测量的数据上执行相同操作，会直接得到 `VolumeData` 或 `ImageData`。

```python
from pynbodyext.properties import Camera, VoronoiMeasurement
from pynbodyext.calculate import CalculatorBase, InMemoryResultStore
from pynbodyext.calculate.store.codec import ValueCodec

view = Camera((0, 0, 0), (0, 0, 1), 24, 24, (96, 64))
smoothed = volume.smooth("300 pc")
plane = smoothed.gradient("x").slice("z", 24)
metric = smoothed.project(view).psf(fwhm="1 kpc").post.gini()
score = CalculatorBase.from_key(metric.signature_key)(gas)
instant = volume(gas).post.smooth(sigma="300 pc").slice("z", 24)
```

- 高斯标准差的裸数单位为 kpc。每根轴内部必须等间距，各轴间距可以不同。
  滤波在 4σ 截断，按有限邻居的权重归一化，保留原来的缺测格点。仅周期网格会跨边界取值。
  为限制临时内存，每根周期轴的核半径上限为 1,048,576 个格点。
  孔洞与有限边界附近的滤波可能改变积分质量。
- `gradient("x")` 按物理单元中心求导，支持不等距网格。内部采用三点差分，
  有限边界采用单侧斜率，周期网格跨边界取邻居。差分涉及的缺测值会传播。
  导数单位为原场单位除以 kpc。
- `slice("z", -1)` 选取最后一个 z 层。剩余轴依次成为图像横轴和纵轴，不乘路径长度。
- 自定义操作时，将 `VolumePost[T]` 的子类声明为冻结的数据类，指定唯一的 `name`，
  实现 `process(self, value: VolumeData) -> T`。返回新网格时可继承 `VolumeTransform`。
  输入数组为只读视图。重放前需导入定义该操作的模块。
- 用三维字段的 `.volume` 属性创建体数据配方，当前使用 `value.volume_plan`。
  使用旧操作 `value.as_volume` 的配方不再支持重放，请从原始输入重新构建。

### 保存气体生成点，切换视角

需保留所有可能影响视野的气体生成点，并确认粒子位置就是网格生成点。
仅周期盒指定 `boxsize`。裸数长度以 kpc 为单位。`"1 Mpc a h^-1"` 等符号长度
在运行时用快照的宇宙学参数换算。

```python
codec = ValueCodec(portable_only=True)
store = InMemoryResultStore(codec=codec)
mesh = VoronoiMeasurement(("rho",))
data = mesh(gas, store=store)
restored = mesh(gas, store=store, reuse=True)
column = mesh.project(view, field="rho").psf(fwhm="1 kpc")(gas)
voronoi = restored.scene()
another = voronoi.project(view, field="rho", statistic="coverage")
```

`VoronoiData` 保存物理生成点、所选标量场及显式周期，缺测值对应的生成点仍保留。
存储量随气体单元数和场数增长。多视角投影、梯度重建和渲染时可复用 `voronoi`，
避免反复构建索引。筛掉气体会改变剖分，只裁剪相机视野可以保留剖分。

### 处理线性通道

这里的 `frame` 来自开头的线性渲染示例。若各波段已分别测量，可将有序的
`ImageData` 映射传给 `MultibandImage`。构造时会检查轴标签、单位、边界、形状与换算上下文。
天空坐标是否真正配准仍需使用者确认。

```python
bands = frame.multiband()
observed = bands.psf(fwhm="500 pc").expose({"R": 1.1, "G": 1.0, "B": 0.9})
noisy = observed.noise(sigma=0.001, seed=42)
restored = codec.decode(codec.encode(noisy))
ratio = restored.ratio("R", "G")
contrast = restored["G"].post.gini()
rgb = restored.to_rgb(white=5, softening=0.03)
```

`expose` 施加无量纲增益。各波段的高斯噪声按波段名独立生成，改变波段顺序也可复现。
存储会保留波段顺序和每个通道的处理历史。`color(a, b)` 对单位兼容的正通量计算
−2.5 log₁₀(a/b)。解释为物理星等差需要相同的零点和已标定的输入。此例的速度颜色仅作展示。
测量使用线性值，最后用 `to_rgb` 生成显示图像。

## 标量投影与 RGB 渲染共用相机

这里重新使用开头示例中的笛卡尔网格 `scene`。
正交相机 `Camera` 使用长度有限的平行射线。中心、宽度和深度默认以 kpc 为单位，也接受兼容的带单位数值。
分辨率按（水平，垂直）给出。北向投影到图像上方，观测者在射线起点一侧。
透视相机在切平面上均匀排列像素。近端距离与深度按径向长度计算，视场角给出以度为单位的全角。

```python
from pynbodyext.properties import project_grid
from pynbodyext.calculate import ProjectionImage

camera = Camera.perspective(
    observer=[0, 0, -40], normal=[0, 0, 1], north=[0, 1, 0],
    fov=(30, 20), near="15 kpc", depth="50 kpc", resolution=(96, 64),
)
stats = project_grid(scene, camera, field="density")
column = ProjectionImage("integral").apply(stats)
print(stats["solid_angle"].units, column.shape)
```

`project_grid` 接受体数据映射和对齐的 ParticleDeposit 结果。输出标量按分箱轴序排列。
已有的 OffAxisProjection 配方也支持 `.image("integral")`。选出的图像与渲染帧均按（行 y，列 x）排列，
第一行位于图像下缘。透视图的像素边界无量纲，天球几何可从 angular_edges 与 solid_angle 读取。
积分始终是场值乘穿行长度再求和。正权重影响均值与方差。覆盖率表示请求路径中具有有限数据的长度占比。
无覆盖时，标量积分为 NaN。

## 反转穿过气体的顺序

将速度颜色固定在原相机坐标系里，只交换同一个盒子的近端与远端。将反向视图的列左右翻转，
即可对齐到相同的天空位置。这里单独检验前景吸收的影响，保留原来的速度符号，未模拟第二位观测者
测得的多普勒速度。正反两向的总透射率一致。关闭吸收时两张图只有舍入误差，开启吸收后，
前景气体会改变各速度分量的可见程度。

```python
from pathlib import Path
import numpy as np
from examples.render_volume import build_scene, velocity_transfer
from pynbodyext.imaging.volume import Camera

disk, front, _ = build_scene(Path("testdata/arepo/agora_100.hdf5"), inclination=83)
back = Camera(front.center, -front.normal, (36, 24), front.depth, front.resolution)


def compare(tau10):
    tf = velocity_transfer(tau10)
    a = disk.render(front, tf)
    b = disk.render(back, tf)
    np.testing.assert_allclose(a.transmittance, b.transmittance[:, ::-1], atol=1e-13)
    return a.rgb, b.rgb[:, ::-1]


clear_a, clear_b = compare(0)
np.testing.assert_allclose(clear_a, clear_b, rtol=1e-12, atol=1e-13)
a, b = compare(0.45)
delta = np.abs(a - b).max(axis=-1)
print(delta.max(), np.count_nonzero(delta > 0.01))
```

## 直接追踪气体单元

当 `gas["pos"]` 保存网格生成点、每个场在各单元上有一个强度量时，可以使用
`VoronoiVolume`。视野外的点也可能影响内部单元，提前筛掉这些点会改变剖分。
下例保留 AGORA 快照中全部 119,065 个气体单元。

```python
from pathlib import Path
import numpy as np
import pynbody
from pynbodyext.imaging.volume import Camera, TransferFunction, VoronoiVolume

source = Path("testdata/arepo/agora_100.hdf5")
sim = pynbody.load(str(source))
sim.physical_units()
gas = sim.gas
center = np.asarray(gas["pos"].in_units("kpc"))[np.argmin(gas["phi"])]
mesh = VoronoiVolume.from_gas(gas, "rho")
camera = Camera(center, [0, 0, 1], (36, 24), 36, (120, 80))
column = mesh.project(camera, field="rho")

indices, dl = mesh.chords(center - [0, 0, 18], center + [0, 0, 18])
print(len(indices), dl.sum(), column.units)
tf = TransferFunction().constant(
    color="orange", weight_field="rho", reference="1e7 Msol kpc^-3"
).opacity("rho", reference="1e7 Msol kpc^-3", strength=0.25)
frame = mesh.render(camera, tf)
frame.draw(white=4, softening=0.09)
```

中心射线有 64 段正长度弦段。`indices` 对应原始气体数组的行号。
默认积分对密度乘以穿行长度求和，保留物理单位。`statistic="mean"` 按长度求均值，
可再乘 `weight_field` 给出的正权重。`statistic="coverage"` 返回场值有限的路径占比。
缺失值按透明处理。整条射线都没有有限样本时，覆盖率为零，标量积分为 NaN。

索引复制坐标和指定的场。自备数组时可以用 `VoronoiVolume(positions, rho=density, speed=speed)`，
每个点对应一个标量，长度以 kpc 或兼容单位给出。开放边界下，即使射线超出生成点的凸包，
最近单元仍延伸到射线端点。周期快照需要显式传入 `boxsize=sim.properties["boxsize"]` 或
三个方向的物理边长。带有快照换算信息的位置数组可解析宇宙学尺度因子和哈勃参数。
位置、物理场、相机中心和盒长应采用一致的坐标系。

追踪器在射线端点、候选生成点的中垂面上查询 k-d 树，定位最近单元发生变化的位置，
无需指定采样步长。同一个点的不同周期映像在追踪过程中分别处理。
这种方法重建输入生成点决定的欧氏 Voronoi 剖分，未读取模拟原有的面和梯度。
射线跨越过多周期或每批穿过数百万个单元时，可能需要缩短射线或减小 batch_size。
需要从图像估算质量时，应检查分辨率收敛性。穿过像素中心的射线只能采样单元的一部分投影面积。

## 逐帧生成环绕动画

```python
from pynbodyext.imaging.volume import CameraPath

path = CameraPath.orbit(camera, frames=120, axis=(1, 0, 0))
first = next(path.render(mesh, tf))
rgb = first.to_rgb(white=4, softening=0.09)
print(rgb.shape, path[30].normal)
```

正的旋转角按右手定则绕指定轴转动。默认旋转中心为正交相机的体积中心或透视相机中央射线的中点。
可用 `pivot` 指定旋转中心。默认不包含最终角度，避免循环时重复一帧。
要让一段开放圆弧包含终点，设置 `endpoint=True`。自定义轨迹可以用
`CameraPath([camera_a, camera_b])`，各相机分辨率需相同。`path.render` 支持笛卡尔场和
Voronoi 场，逐帧返回结果。传递函数既可固定，也可由相机动态生成。
视向速度着色时需针对每台相机重新计算速度投影，单独切换传递函数不会改变原来的场值。

[动画示例](../examples/animate_volume.py)围绕**同一快照**的 x 轴旋转。
蓝、橙、乳白三个高斯窗的峰值分别对应 10⁵、5 × 10⁶ 和 2 × 10⁸ Msol/kpc³ 的密度，
标准差均为 0.76 dex。各帧按密度加权，固定吸收系数的换算规则及反双曲正弦拉伸参数。
画面覆盖 44 × 24.75 kpc，深度 36 kpc。将支持 libx264 的 FFmpeg 放入 PATH 后，
可用下列命令生成六秒的循环动画。

```sh
uv run --no-sync python examples/animate_volume.py --width 320 --frames 144 --fps 24 --workers 5 --output agora-orbit.mp4
```

`--workers 1` 每次只处理一帧，并发工作线程越多，内存中的分批数据越多。
不使用编码器时，`movie_frames` 可直接输出从上到下排列的 RGB 字节数组。
输出文件名需未被占用。更新源码后，[重新编译扩展](../cpp/README.zh-CN.md)即可启用
C++ 内核，加速笛卡尔和 Voronoi 网格的穿胞、气体传递系数计算、有序发射合成及恒星消光。
重建后的 Voronoi 场还可使用原生中点计算、梯度采样和标量积分。旧版扩展缺少的内核由
NumPy 或 SciPy 补足。[AGORA 基准](../benchmarks/README.zh-CN.md)在相同快照和相机下对照各条路径。
Voronoi 射线端点等距且归属不明确时回退到 SciPy。
添加梯度和恒星光源、用固定相机跟踪同一次模拟的操作见[星气联合渲染与多快照演化](evolving_volumes.zh-CN.md)。

## 选择展示用系数

TransferFunction 的每次构造操作都返回新对象。常数层、高斯窗和左闭右开的顶帽窗
叠加每 kpc 的线性 RGB 发射量。权重场与正参考值的比值缩放响应。
对数高斯窗使用带物理单位的中心值，宽度以 dex 为单位。吸收层叠加以 kpc⁻¹ 为单位的吸收系数，
也可以使用 log₂(1 + 场值/参考值)。这些系数只用于可视化。需要带物理单位的定量输运时，请使用独立的 ray_transfer 求解器。

顶帽窗含下界、不含上界。例如，上界为 `"100 pc"` 时，单位为 pc 的场值 100 和单位为 kpc 的场值 0.1 都在窗外。紧邻上界且可分辨的较小值仍在窗内。调整该窗不会改变标量积分。

每一批射线按穿过的单元一次收集各场。厚度 L、光深 τ 的均匀层贡献为发射率乘以 L，
再乘以 (1 − exp(−τ))/τ，其中最后一项在光深为零时取极限值 1。所有更靠近观测者的层都会衰减这项贡献。
缺失输入的弦段视为透明，并从覆盖长度中扣除。若窗口权重为零，速度未定义不影响覆盖率。
空射线呈黑色，透射率为 1，覆盖率为 0。查看 `frame.rgb` 可获得显示裁剪前的结果。
`frame.to_rgb(white=5, softening=0.03)` 对最亮通道做反双曲正弦拉伸。比较不同帧时请固定显示范围。
