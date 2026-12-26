# 重建气体场、叠加恒星并追踪多快照演化

[English](evolving_volumes.md) · [相机与传递函数](volume_rendering.zh-CN.md) · [可运行示例](../examples/evolve_volume.py) · [设计](adr/0041-evolving-volume-scenes.md)

## 单个快照

下面使用本地 pynbody AREPO 测试数据。粒子保留物理坐标，相机对准恒星位置的中位数。
视野外的生成点也可能拥有视野内的一段射线，需要保留所有相关生成点。

```python
from pathlib import Path
import numpy as np
import pynbody
from pynbodyext.imaging.volume import (
    Camera, JointScene, StellarLayer, TransferFunction, VoronoiVolume,
)

source = Path("testdata/arepo/agora_100.hdf5")
sim = pynbody.load(str(source))
sim.physical_units()
center = np.median(np.asarray(sim.s["pos"].in_units("kpc")), axis=0)
camera = Camera(center, [0, -0.72, 0.694], (26, 16.25), 18, (128, 80))

cells = VoronoiVolume.from_gas(sim.gas, "rho")
gas = cells.with_gradients("rho", neighbors=12)
column = gas.project(camera, field="rho")
stars = StellarLayer.from_stars(sim.s, reference="1e4 Msol", color="#ffca80")
tf = TransferFunction().constant(
    color="steelblue", weight_field="rho", reference="1e7 Msol kpc^-3"
).opacity("rho", reference="1e7 Msol kpc^-3", strength=0.12)
scene = JointScene(gas, stars)
frame = scene.render(camera, tf, batch_size=512)
frame.draw(white=13, softening=0.8)
```

也可以直接调用 `gas.render(camera, tf, stars=stars)`。需要配合 CameraPath 或
VolumeSequence 时，用 JointScene 绑定恒星。规则网格 VolumeData 同样支持恒星源。
原有纯气体调用和归档的测量结果保持不变。

### 选择重建方式

- `cells` 保留原始分片常数场，可用作对照。
- `with_gradients("rho")` 默认用最近的 16 个邻居拟合梯度，每个差分方程除以相应的基线长度。
  无法约束的方向导数为零。快照中不需要预先保存 AREPO 梯度。
- `with_gradients(gradients={"rho": grad}, reference_points=centroids)` 使用外部梯度，
  形状为 (N, 3)，单位是场单位除以物理 kpc 或兼容单位。参考点默认为生成点。
  如果场值定义在单元质心，应传入对应质心。
- 默认开启限幅。外部梯度重建的值限制在局部极值范围内。对自行拟合的梯度，还要求斜率模长
  乘最长有效基线不超过中心值到两个局部极值距离的较小者，场值也限于这个对称范围。
  这样会抹平局部极值，同时降低高密度邻居对稀薄气体的影响。
  `limit=False` 允许无限制外推，可能产生负密度。
- `project` 对限幅后的线性场分段积分，权重为线性场时保留乘积的交叉项。RGB 传递函数可能是非线性的。
  `gas.render(camera, tf, stars=stars, samples_per_cell=8)` 将每个弦段等分成八段并在各段中点采样。
  对重建场默认每段取四个样本。陡峭的窗函数需要增加采样并检查收敛性。

局部拟合和像素中心采样都无法保证原有单元质量守恒。应分别检查分片常数图、像素分辨率和参考点。
在 A1 的对照中，仅限制局部极值时，致密气体会过度影响相邻的稀薄单元。
限幅后的剩余差异见[数值验证](https://github.com/wx-ys/pynbody-extras/blob/b06fdefa70d54fbc06ac57bb515a834eb210f6c8/docs/work/FEAT-0052/handoff.md)。
对于有限域或周期网格，可使用[守恒重建](conservative_starlight.zh-CN.md)，将斜率锚定在实测体积
质心以保留各单元积分。该指南还介绍了恒星族合成与三波段消光。

### 星光与深度

`StellarLayer(positions, rgb)` 接受一对 (N, 3) 数组。无单位坐标按 kpc 解释，
线性探测器强度应非负。便捷构造器将权重除以正参考值，再乘以颜色和强度。
质量加权只用于展示。模型未计算星族合成、散射或距离平方反比衰减。

每颗恒星用双线性权重向相邻像素分配信号。位于视野内的点源即使靠近边缘也保留其总信号。
每个像素按相机到恒星之间的光深计算衰减，计入恒星所在单元中位于恒星前方的那一段。
透视相机使用径向深度。缺失气体视为透明。星光不改变气体覆盖率或透射率。
如果气体具有周期性，需要显式提供希望显示的恒星周期映像。

### 原生几何追踪

[重新编译可选的 C++ 扩展](../cpp/README.zh-CN.md)可启用 Voronoi 加速。
原生索引独立持有生成点数据，复用 SciPy k-d 树的公开空间排列，自行构建和遍历包围盒。
安装旧版扩展或遇到射线端点等距歧义时，回退到 SciPy。局部梯度拟合使用 SciPy 和 NumPy。
穿胞结果保留原来的生成点编号、遍历顺序与 kpc 单位。

## 追踪同一模拟的时间演化

请按时间顺序给出同一运行的快照路径。示例读取采用同一坐标系的单文件、非共动 AREPO HDF5 快照。
文件头的 Time 乘以 UnitLength_in_cm 并除以 UnitVelocity_in_cm_per_s，得到秒数，再换算为 Myr。
示例拒绝宇宙学运行。对宇宙学快照，应向 VolumeSequence 传入独立核验的宇宙年龄。
请勿将尺度因子直接作为时间。

```python
from functools import partial
from pathlib import Path
from examples.evolve_volume import elapsed_time, fixed_camera, load_scene, transfer_function
from pynbodyext.imaging.volume import VolumeSequence

def snapshot_views(files: list[Path]):
    series = VolumeSequence((elapsed_time(p), partial(load_scene, p)) for p in files)
    camera = fixed_camera(files[0], width=416)
    for frame in series.render(camera, transfer_function(), batch_size=512):
        print(frame.time.in_units("Myr"), frame.source_indices, frame.is_snapshot)
        yield frame.to_rgb(white=13, softening=0.8)
```

时间必须严格递增。无单位数值按 Gyr 解释。对带单位的时间向量，
请用 `VolumeSequence.from_times(times, loaders)` 在逐个取值前保留时间单位。
零参数加载器在渲染完成后释放当前场景。直接传入的场景对象会持续占用内存。

将下列路径替换为本地快照。省略 `--dissolve-frames` 可为每个输入快照生成 PNG。
加入 `--constant` 可对比分片常数结果。输出目录需尚未存在。生成视频需支持 libx264 的 FFmpeg。

```sh
uv run --no-sync python examples/evolve_volume.py run/snapshot_005.hdf5 run/snapshot_006.hdf5 run/snapshot_007.hdf5 run/snapshot_008.hdf5 run/snapshot_009.hdf5 run/snapshot_010.hdf5 --width 416 --dissolve-frames 121 --fps 20 --output joint-movie
```

视频模式下，仅与输出时刻重合的原始快照另存为 PNG。相机与显示拉伸参数始终固定。
过渡帧按实际时间间隔在线性图像上混合，随后才做显示拉伸，最多缓存相邻两张源图。
`is_snapshot` 标识原始快照帧，`source_indices` 给出从零开始的输入序号，
`fraction` 给出较晚图像的权重。过渡帧只供展示，不能用来测量粒子轨迹、质量通量或中间时刻的物理状态。
