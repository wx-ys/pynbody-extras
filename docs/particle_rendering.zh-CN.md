# 逐粒子着色与远程预览

[English](particle_rendering.md) · [完整示例](../examples/particle_observations.py) · [性能](particle_scaling.zh-CN.md) · [有限 SPH 视线](sph_cameras.zh-CN.md) · [运动与相机组](particle_motion.zh-CN.md)

在仓库根目录运行 `uv run --no-sync python -X utf8 examples/particle_observations.py --output .cache/particles.png`。示例生成一个合成星系盘，无需下载快照。上排显示气体着色图和叠加恒星后的图像。下排测量气体面密度和质量加权温度。灰色表示该处的射线未采到有效贡献。

## 选择着色顺序

给两张测量图联合配色时可用 `viz.bivariate`。想展示同一视线上的混合组分时，可在投影前给每个粒子着色。下例中的蓝、红粒子相互重叠，质量比为二比一。色表中间的绿色没有贡献。

```python
import numpy as np
from pynbodyext import viz

gas = {"pos": np.array([[0, 0, 0], [0, 0, 0]]), "mass": np.array([2., 1.]),
       "temp": np.array([1e4, 1e7]), "smooth": np.array([0.3, 0.3])}
cam = viz.Camera((0, 0, 0), (0, 0, 1), (4, 2), 2, (64, 32))
style = dict(smooth="smooth", color="temp", scale="log", limits=(1e4, 1e7),
             cmap=[[0, 0, 1], [0, 1, 0], [1, 0, 0]])
scene = viz.particles(gas, **style)
raw = scene.linear(cam)
np.testing.assert_allclose(raw[..., 2], 2 * raw[..., 0])
assert raw[..., 1].max() == 0
stars = {"pos": [[0.5, 0, 0]], "mass": [0.3]}
both = scene.add(stars, color=(1, .8, .5), brightness=.5)
rgb = both.image(cam, exposure=.1, min_radius_px=.8)
assert isinstance(rgb, viz.RGBImage) and rgb.shape == (32, 64)
```

请统一物理参考系，显式提供周期副本。预览借用输入数据，每次投影时读取。位置、平滑长采用 kpc，质量默认用 Msol。可用 `intensity=None` 给每个粒子相同强度，也可传入非负列名。需要时再乘以无量纲的 `weight` 字段和该族亮度。可以用 `intensity_unit` 和 `color_unit` 换算单位。各输入应使用统一的物理刻度，裸数组默认已采用指定单位。

- `color` 支持固定 RGB 三元组、每粒子一行的 RGB 数组、RGB 字段名或标量字段名。RGB 各分量无量纲且位于 [0, 1]。标量可用具名色表如 `"inferno"`，也可以像上例一样传入线性插值的 RGB 表。对数配色要求正值。颜色上下限采用指定的颜色单位。单族数据省略范围时使用全体粒子的最小值和最大值，常量映射到色表中点。
- `linear` 以 [y, x, RGB] 顺序返回每平方 kpc 的三通道权重和。`preview` 对合图的每个通道统一应用一次 `1 - exp(-exposure * linear)`。`image` 保留物理边界，可在 `viz.panels` 里配准绘图。颜色用于显示。需要恒星族光度和前景消光时见[恒星测光](conservative_starlight.zh-CN.md)。
- 正交点投影包含坐标下界和近端，排除上界和远端。平滑预览沿深度筛选粒子中心，再于像素中心采样完整的投影三次样条核。设 `min_radius_px=p` 时，平滑长换为 `hypot(h, p * max(dx, dy))`。点粒子在该公式中取 h = 0。展宽会减少闪烁，也会改变局部权重。离散采样不保证质量守恒。需要在近、远端截断核时用[有限 SPH 视线](sph_cameras.zh-CN.md)。

## 分块读取与多进程合图

提供一个每次调用都会重新创建迭代器的工厂函数。逐粒子数组使用字段名引用。跨块使用固定的标量配色上下限。筛选范围为左闭右开，数值采用转成显示单位前的原列物理刻度。筛选在确定色标后屏蔽贡献，所有条件共同作用于每一族。

```python
def blocks():
    for i in range(2):
        yield {key: value[i:i+1] for key, value in gas.items()}

stream = viz.particles(blocks, **style)
np.testing.assert_allclose(stream.linear(cam), raw)
cold = stream.preview(cam, cuts={"temp": (1e3, 1e5)})
assert cold[..., 0].max() == 0 and cold[..., 2].max() > 0
```

磁盘数据可以在工厂函数内通过 [iter_hdf5_particles](../pynbodyext/extensions/properties/particle_chunks.py) 读取。将数据集名称映射为 pos、mass 和配色需要的字段。用 [iter_arepo_particles](../pynbodyext/products/arepo.py) 时，需重命名返回的原始列，并逐粒子提供适用的平滑长。保留中心在画幅之外、核能伸进画面的粒子。读取时若按中心裁剪，可能丢失这些粒子。输入内存随块大小变化，完整探测器与归约缓冲仍需驻留内存。

已有 MPI 通信器的程序可在所有进程上调用 `stream.linear(cam, comm=comm)`。按行或文件划分输入，每行只分给一个进程。无任务的进程也要以空迭代器参与调用。各进程使用相同图层配置、单位刻度、筛选条件与相机。先通过小型 `allgather` 汇报本地错误并核对设置，再以 float64 数组执行 `Allreduce` 求和。每个进程都收到完整结果。`preview(..., comm=comm)` 在合图后于各进程本地统一曝光。仅适用于可加信号。库不会启动 MPI 或分发输入文件，请在目标集群核验通信配置。

宽核较多时可尝试 `multiresolution=True`。使用同一相机，通过[基准程序](particle_scaling.zh-CN.md)比较 NumPy 和可选的 WebGPU 后端。小图或多次设备调度可能使 GPU 更慢。

## 从另一个进程控制相机

以下本机示例与 SSH 会话使用相同的二进制管道。它从工作进程请求合成气体盘的图像并按温度筛选。有图形界面时，取消 show 调用前的注释即可交互。

```python
import subprocess
import sys
from pynbodyext import viz

command = [sys.executable, "-X", "utf8", "examples/particle_observations.py", "--serve"]
with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
    client = viz.RemoteParticles(worker.stdout, worker.stdin)
    camera = viz.Camera((0, 0, 0), (0, .55, 1), 18, 12, 256)
    viewer = viz.explore_particles(client, camera, exposure=4e-7,
                                   preview_size=96, min_radius_px=.85)
    viewer.select(temp=(1e3, 1e5))
    viewer.rotate(15, 10)
    assert viewer.refine().shape == (256, 256, 3)
    viewer.select()
    # viewer.show(block=True)
    viewer.disconnect()
    worker.stdin.close()
    assert worker.wait(timeout=30) == 0
```

连接远程主机时，将命令换成 `["ssh", "-T", "cluster", "python -X utf8 /path/to/worker.py"]`，使用已有的 SSH 配置和远端项目环境中的解释器。工作进程加载选好的数据源，调用 `viz.serve_particles(scene, filters=("temp",), max_side=2048, backend="auto")`。标准输出专供二进制协议使用，日志写入标准错误。请使用经过认证的私有连接。库不监听网络端口，也不接受客户端提供的可执行指令或文件路径。可筛选的字段名由工作进程指定。

拖动旋转，按住 Shift 拖动平移，双击将画面内的点移到中心，滚轮缩放，按 0 回到初始相机。用 `viewer.set_exposure(1e-6)` 改变亮度。空闲计时器会请求完整显示分辨率。请求同步执行，工作进程传回 RGB8，本地浮点值的步长为 1/255。最后一次绘制结束后再断开交互并关闭工作进程的输入流。连接损坏后应重建会话。需要定量观测和回放时见[科学观测交互指南](interactive_observations.zh-CN.md)。
