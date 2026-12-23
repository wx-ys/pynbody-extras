# 交互探索三维数据并复现观测

[English](interactive_observations.md) · [场景与相机指南](../pynbodyext/viz/README.zh-CN.md) · [可运行的旋涡盘示例](../examples/viz_explore.py)

用 `viz.explore(source, view)` 移动相机、检查单条光线和保存视角。选好视角后，用 `viewer.observe()` 在指定的完整探测器分辨率上测量。从仓库根目录运行[旋涡盘示例](../examples/viz_explore.py)，程序会在内存中构造一个旋转的盘，将面密度图与密度加权速度图联动。无需快照或 GPU。

```sh
uv run --no-sync python examples/viz_explore.py
uv run --no-sync python examples/viz_explore.py --output disc.png --recipe view.json
uv run --no-sync python examples/viz_explore.py --replay view.json --output replay.png
```

第一条命令需要 Matplotlib 的交互式图形后端，后两条使用 Agg。想保存自己选的视角时，只加 `--recipe view.json`，调整后关闭窗口。示例保存速度图的会话，再用它的相机重建面密度图。

如果系统默认使用 GBK 等旧编码，示例脚本会在加载 pynbody 2.8 的配置前，自动用同一个 Python 解释器以 UTF-8 模式启动。设置仅对本次命令生效。在这类系统中执行下方 Python 片段或其他脚本时，可用 `uv run --no-sync python -X utf8` 启动解释器，或先在当前 PowerShell 窗口执行 `$env:PYTHONUTF8 = "1"` 再启动 Python。

## 用手算检查测量

依次执行下面的 Python 代码。初始视角下，每条光线穿过四段各长 1 kpc 的网格。密度依次是 1、2、3、4，得到的面密度为 10 Msol/kpc²。初始视向速度是 0、10、20、30 km/s，按密度加权的均值是 20 km/s。

```python
import numpy as np
from pynbodyext import viz

z = np.indices((4, 4, 4))[2]
cube = viz.grid(
    {"rho": 1.0 + z, "vx": np.full_like(z, 7.0), "vy": 0.0*z, "vz": 10.0*z},
    axes=("x", "y", "z"), edges=(np.arange(5) - 2.0,) * 3,
    units={"rho": "Msol kpc^-3", "vx": "km s^-1", "vy": "km s^-1", "vz": "km s^-1"},
)
scene = viz.scene(cube)
cam = viz.Camera((0, 0, 0), (0, 0, 1), 4, 4, 32)
request = (viz.view(cam).vector("v", components=("vx", "vy", "vz"))
           .integral("rho", name="column")
           .mean("v.los", weight="rho", name="speed"))
v = viz.explore(scene, request, field="speed", preview_size=12)
assert v.preview().shape == (12, 12)
obs = v.observe()
np.testing.assert_allclose(obs.image("column").data, 10)
np.testing.assert_allclose(obs.image("speed").data, 20)
assert obs.image("speed").shape == (32, 32)
```

[矢量声明](vector_views.zh-CN.md)随相机方向改变。视向正方向从近端指向远端，两个横向分量为 `v.horizontal` 和 `v.vertical`。先投影各个样本，再做加权统计。如要扣除整体运动，请先在输入坐标系中处理。已经投影好的标量速度不会随相机旋转。目前矢量分量需要采用分片常数。

## 移动相机

调用 `v.show()` 打开窗口。用 `v.show(ax=ax, colorbar=False)` 可以嵌入已有画布。保留查看器对象，关闭工具栏的平移和缩放模式。使用快捷键时将指针放在图像上。

| 操作 | Python 对应方法 | 效果 |
| --- | --- | --- |
| 按住左键拖动 | `v.rotate(15, -10)` | 先偏航再俯仰，单位为度 |
| Shift 加拖动 | `v.pan("250 pc", 0)` | 沿探测器平面平移，裸长度按 kpc 解释 |
| 滚轮 | `v.zoom(2)` | 将视野跨度减半。全景相机始终覆盖全天。 |
| 双击 | `v.focus((16, 16))` | 选择达到最高正密度的第一段的中点 |
| `[` 或 `]` | `v.show_field("column")` | 切换输出并重置与物理量有关的色标范围 |
| `t` | `v.lock_colors()` | 锁定标量色标范围。再按一次，或调用不带范围的 `v.set_colormap("viridis")` 恢复自动调节。 |
| `b` | `v.show_rgb(white=1)` | 如果请求包含渲染，显示 RGB |
| `0` | `v.home()` | 恢复初始相机并保留当前显示样式 |

可传入已经测量的笛卡尔网格、叶网格、Voronoi 体或星气联合体，也可以先包装成场景。会话期间请保持输入不变。单幅二维结果没有重新计算视角所需的三维信息。标题会标出当前分辨率和预览状态。查看器根据同步测量耗时调节下一次预览的长边像素数，最多为 `preview_size`。默认目标是每秒 20 帧，实际帧率取决于数据和硬件。停止操作约 240 毫秒后，图形后端的计时器请求完整测量。使用静态后端时，调用 `v.refine()` 主动细化。完整测量期间窗口可能短暂停顿。

改变颜色或在已经请求的输出中切换会复用当前测量。移动相机后重新计算。会话内图像按只读方式使用，修改前先复制 `.data`。做科学分析或保存结果时，用 `v.observe()` 获取完整观测，或将 `v.view` 绑定到已有计算流程。关闭窗口或调用 `v.disconnect()` 可释放事件回调并退出联动组。

## 检查三维位置

```python
pixel = (16, 16)
ray = v.inspect(pixel, field="rho")
np.testing.assert_allclose(ray.depth, [0.5, 1.5, 2.5, 3.5])
hit = v.focus(pixel, method="first_surface", threshold="3 Msol kpc^-3")
np.testing.assert_allclose(hit, [0.0625, 0.0625, 0.0])
v.home()
```

像素坐标按**完整探测器**的 `(x, y)` 从零开始计数，数组按 `[y, x]` 索引。若非负密度场使用其他名称，设置 `focus_field`。`weighted_depth` 按场值乘路径长度加权各段中点。`first_surface` 取首个达到或超过阈值的有限段的入口。也可用 `depth="1 kpc"` 直接指定距近端的距离，梯度重建场也能用这种方式对焦。自动选择没有命中时返回 `None` 并保持相机不动。正交相机移动到选定的中心，径向相机在观察者原位转向。

## 比较两种测量

```python
column, speed = obs.image("column"), obs.image("speed")
limit = viz.color_limits(speed, scale="symmetric")
v.set_colormap("RdBu_r", scale="symmetric", limits=limit)
pair = viz.bivariate(column, speed, xscale="log", yscale="symmetric")
assert pair.rgba.shape == (32, 32, 4)
# pair.display() 绘制图像和双轴图例。
```

`color_limits(a, b, ...)` 先将其他图换算到第一幅图的单位，再合并有限像素，默认使用第 1 和第 99 百分位。对数色标忽略非正值，对称色标以零为中心。跨视角比较时，建议以**完整图**确定并固定范围，保持单位一致。在预览阶段按锁定键会使用当时的预览像素。

`bivariate` 检查两幅图的像素边界是否兼容，调用者需确保它们来自同一物理视角。第一幅图决定明度，第二幅图决定色相。也可以用取值在 [0, 1] 的 `[ny, nx, 3 或 4]` 查色表替换具名色表。任一输入无效时对应像素透明。全空图请显式设置范围。RGBA 数组仅供显示。

## 联动、书签和回放

```python
other = viz.explore(scene, viz.view(cam).integral("rho"), resolution=16)
group = viz.link(v, other)
v.record()
v.bookmark("start", pixel=pixel)
v.rotate(90)
v.bookmark("side")
v.stop()
np.testing.assert_allclose(v.camera.normal, other.camera.normal)
np.testing.assert_allclose(v.observe().image("speed").data, 7, atol=1e-12)
recipe = v.export_recipe()  # 传入路径可同时写出 UTF-8 JSON。
copy = viz.replay(recipe, source=scene)
np.testing.assert_allclose(copy.observe().image("speed").data, 7, atol=1e-12)
assert copy.restore("start").pixel == pixel
path = copy.camera_path(frames=12)
group.disconnect()
```

- 每个查看器可参与一个联动组，成员应共用世界坐标系。默认由第一个相机同步方向、中心和宽度。跨镜头联动时用 `sync=("orientation", "center")`。各探测器保留自己的分辨率、字段和配色。
- 书签可附带原始 `particle_ids` 和像素。它们是标注信息，筛选粒子时需在匹配的快照上使用对应 ID。录制按实际操作经过的秒数记录相机与样式。遍历 `copy.playback()` 可依序应用状态，无需等待原来的时间间隔。`camera_path` 只插值相机姿态，模拟演化时间另行指定。
- 第 1 版 JSON 包括初始相机、控制参数、当前设置、事件与书签。内存数据回放时需传入同一数据和参考系，配方不含数据指纹或原始样本。对于已存储的固定版本引用，用 `viz.explore(ref, request, db=db)` 打开，再用所属数据库执行 `viz.replay(recipe, db=db)`。运行时可另选显示后端。

## 选择预览方式

[空间抽样与 SPH](particle_previews.zh-CN.md)介绍如何复现粒子子样本和共享邻域。用[首个阈值表面](threshold_surfaces.zh-CN.md)测量完整的入口深度图。选中正交相机的峰值深度图后，调用 `v.shade()` 可显示明暗起伏。含渲染的观测还可以用 `v.rgb(white=2)` 保留超过 1 的线性高光。Matplotlib 显示 RGB 时会裁切到可显示范围。

[粒子预览、光照与 HDR](preview_effects.zh-CN.md)可选用 WebGPU。查看器的 `backend` 用于光照和 HDR，粒子投影单独调用 `viz.particle_preview`。科学观测与对焦均走已有测量流程。建议先用 NumPy，再用[预览基准](../benchmarks/compare/viz_preview.py)在有代表性的输入上比较不同设备。
