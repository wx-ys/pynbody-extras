# 预览粒子运动、组合相机与逐帧续写

[English](particle_motion.md) · [可视化](../pynbodyext/viz/README.zh-CN.md) · [粒子预览](particle_previews.zh-CN.md) · [时间序列](evolving_volumes.zh-CN.md)

`viz.ParticleMotion` 将运动的粒子画在插值得到的单个位置。
`viz.VolumeSequence` 混合两幅渲染图像。定量测量请使用原始模拟输出。

## 按物理时间匹配粒子

下面的粒子 7 在 1 Gyr 内向右移动 4 kpc。粒子 8 只出现在第一次快照中。
在中间时刻，粒子 7 在图像中心产生单个峰，粒子 8 的显示权重降为一半。

```python
import numpy as np
from pynbodyext import viz

start = {"iord": [7, 8], "pos": [[-2, 0, 0], [-3, 0, 0]], "mass": [1, 2]}
stop = {"iord": [7], "pos": [[2, 0, 0]], "mass": [1]}
motion = viz.ParticleMotion(
    [(0, start), ("1000 Myr", stop)], fields={"mass": "Msol"}, missing="fade"
)
cam = viz.Camera((0, 0, 0), (0, 0, 1), (7, 1), 2, (7, 1))

def preview(state):
    layer = viz.particles(state, weight="motion_weight", color=(1, 0, 0))
    return layer.preview(cam, exposure=0.5)

middle = motion.at("500 Myr")
np.testing.assert_allclose(middle["pos"][:, 0], [0, -3])
np.testing.assert_allclose(middle["motion_weight"], [1, 0.5])
images = [preview(state) for state in motion.frames([0, 0.5, 1])]
np.testing.assert_allclose(images[1][0, [0, 3], 0], 1 - np.exp(-0.5))
```

- 每个时刻接受一个粒子族、字段映射、
  [ParticleSample](../pynbodyext/extensions/properties/trajectories.py) 结果或无参加载函数。
  所有时刻使用同一套稳定的整数 ID，每一帧的 ID 必须唯一。
  自定义输入列用 `id_field` 指定，输出统一用 `iord`。
  采样结果只取实际存在的行。对发生分裂或合并的气体单元，
  仅凭 ID 相等无法确定是否一直在追踪同一团物质。
- 按递增的物理时间输入，默认单位为 Gyr。所有位置须使用相同的原点和坐标轴方向。
  无单位坐标按 kpc 解释。用 `{"mass": "Msol", "smooth": "kpc"}` 等映射指定标量字段和单位。
  如需让每个粒子贡献相同的强度，可省略质量列，向 `viz.particles` 传入 `intensity=None`。
- `frames(times)` 先检查时间序列再加载数据。它最多缓存两个时刻的预处理结果，
  复用相邻快照的 ID 配对。使用加载函数可以避免所有快照同时驻留内存。
  每帧输出都有独立数组。原始快照时刻保留输入行序，中间帧按左侧快照的顺序排列匹配项。
  默认 `missing="drop"` 略过只在一侧存在的 ID。用 `"fade"` 时，匹配项之后依次追加
  消失和新出现的粒子。它们的位置保持不变，只有 `motion_weight` 渐变。
  需显式将此列设为绘图权重。
- `method="linear"` 按相邻快照之间的时间比例做线性插值。
  `method="hermite"` 使用受端点速度约束的三次多项式插值位置。
  提供的 `vel` 需为同一物理坐标对时间的导数，默认单位 km/s。
  使用本动速度前，先核对所选参考系中的膨胀、整体运动与旋转。三次插值可能过冲。
  两种模式都线性插值标量。显示用的中间帧不保证物理量守恒。
- `boxsize` 为恒定的物理边长或三个方向的周期，默认单位为 kpc。
  最短周期位移假设每轴位移小于半个周期，恰好相等时取负方向。
  所有位置折回 `[0, boxsize)`。当相机跨越周期边界时，需要将点坐标移到合适的周期映像。

## 观测六个立方体面或两个眼位

所有相机共用同一个实测场景。立方体每个面都是视场角为 90° 的透视探测器，
沿用输入相机的径向范围。六面共覆盖 4π sr。顶面图像的上边朝后，底面的上边朝前。

```python
sky = viz.Camera.panorama([0, 0, 0], [0, 0, 1], 2, (64, 32), near=0.1)
faces = viz.cubemap(sky, resolution=16)
volume = viz.grid({"rho": np.ones((1, 1, 1))}, edges=([-4, 4],) * 3)
scene = viz.scene(volume)

def column(camera):
    request = viz.view(camera).integral("rho", name="column")
    return scene.observe(request).image("column").data

for face in faces.values():
    np.testing.assert_allclose(column(face), 2)
left, right = viz.stereo(faces["front"], baseline="100 pc")
np.testing.assert_allclose(right.center - left.center, 0.1 * sky.horizontal)
```

双目相机沿探测器的水平方向移动两个平行的透视相机。对称的视场使无穷远处的视差为零。
如果舍入导致的位移矢量误差超过基线长度的 1%，请同时平移数据和相机，让观测者靠近原点，再调用 `stereo`。
这些径向视图可用于接受透视相机的场景。上面的粒子预览使用正交探测器。

## 逐帧断点续写

每个序列使用新的输出目录。传入相机路径、相机时间轴或由逐帧 JSON 设置组成的列表。
相机时间轴会逐帧记录物理时间、输入源索引、插值比例和相机配置。下面接着使用粒子示例。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

frames = [{"time_gyr": time} for time in (0, 0.5, 1)]
recipe = {
    "source": "two-particles-v1",
    "camera": cam.to_dict(),
    "renderer": "red-fade-v1",
    "exposure": 0.5,
}

def draw(item):
    return preview(motion.at(item["time_gyr"]))

with TemporaryDirectory() as tmp:
    output = Path(tmp) / "motion-frames"
    files = viz.write_frames(output, frames, recipe=recipe, render=draw)
    np.testing.assert_allclose(np.load(files[1], allow_pickle=False), images[1])
    viz.write_frames(output, frames, recipe=recipe, render=draw, resume=True)
```

正式渲染时，请将示例中的临时目录换成持久保存的目录。
中断后使用 `resume=True` 再次调用，同一目录只使用一个写入者。目录中保存 `frames.json`、
每帧的数值文件 `.npy` 和各文件的 SHA-256 摘要。帧序列或配方变化后会拒绝续写。
丢失或损坏的帧会重新渲染。配方应该记录所有输入版本和显示设置。
写入工具无法自动识别源数组或回调代码的变动。需要保留单位、来源及科学数据时，
请保存实测 Observation 及其对应的存储记录。
