# 为天文图选择配色

[English](plot_colors.md) · [图像处理](../pynbodyext/plot/image/README.zh-CN.md) · [交互查看器](interactive_observations.zh-CN.md)

## 按物理量选色图

| 物理量 | 推荐色图 | 来源与读图方法 |
| --- | --- | --- |
| 面密度、强度 | `arepo_cubehelix` | 采用 [D. A. Green（2011）][green] 的公式和 [Dylan Nelson 在 ArepoVTK 中选用的参数][arepo]。低值端为黑色。 |
| 深色背景上的密度 | `arepo_cubehelix_50` | [ArepoVTK 短表][cut]从蓝灰色起步。仅去掉最暗的 50 个颜色，保留全部测量像素。 |
| 气体密度 | `cmyt.arbre`、`cmyt.dusk`、`cmyt.kelp` | [yt 默认][yt]使用 [Nathan Goldbaum 的 arbre][arbre]。[Cameron Hummels 的 dusk][dusk] 低值端接近黑色，也可以选 [John ZuHone 的 kelp][kelp] 顺序色图。 |
| 视向速度 | `sauron` | Michele Cappellari 与 Eric Emsellem 于 2001 年 7 月 10 日在 Leiden 设计。11 个控制点与 [plotbin][plotbin] 的 `sauron_colormap.py` 一致。使用关于零对称的线性范围，零速度才对应绿色中点。 |
| 有正负的残差 | `RdBu_r` | Matplotlib 提供的 [Cynthia Brewer 设计的 ColorBrewer 色图][brewer]。建议将零值放在中间的中性色处。 |
| 相位、方位角 | `twilight_shifted` | Matplotlib 将 [Bastian Bechtold 的 Twilight][twilight] 平移后得到，[Topsy 默认][topsy]也选用它。固定完整周期，例如 −180° 到 180°。 |
| 温度、密度、速度弥散 | `inferno`、`magma`、`viridis` | [Stéfan van der Walt 与 Nathaniel Smith 设计][viridis]，由 Matplotlib 提供。速度弥散取非负值。 |
| 深度 | `cividis` | [Nuñez、Anderton 与 Renslow（2018）][cividis] 设计，由 Matplotlib 提供。比较不同视角时可固定到相机的深度范围。 |
| X 射线面亮度 | `inferno` 或 `cmyt.xray` | [yt 的 xray][xray] 改编自 Maxim Markevitch 使用的配色，归一化色标最低约 13.6% 的区间显示为黑色。若要分辨这段暗弱结构，建议用 `inferno`。 |

两套 Cubehelix 都采用起点 2、旋转 1.5 圈、色度 1、gamma 0.75。实现按 Green 公式计算，RGB 量化到 8 位，分别保留 256 和 206 个采样点。表中的色图都可以在名称末尾加 `_r` 反转。`vel_cmap` 与 `vel_cmap_r` 仍然是正反向 SAURON 对象的 Python 别名。

## 让一个项目共用一份配色

把 [colors.json](../examples/colors.json) 复制到项目里。UTF-8 JSON 文件可以只写要改的字段，例如 `{"density":"cmyt.dusk","accent":"gold"}`。省略的字段沿用 `ColorScheme()` 的默认值。读入时会检查字段名、色图名和颜色。深色背景、文字和次要文字的颜色取自 [AREPO 示例](../examples/viz_arepo.py)，强调色取自[网格示例](../examples/viz_mesh.py)。

```python
from dataclasses import replace
import numpy as np
from pynbodyext import viz
from pynbodyext.plot.image import ImageData, MapStyle, cmaps

colors = cmaps.ColorScheme.from_json("examples/colors.json")
paper = replace(colors, density="magma", velocity="RdBu_r", accent="gold")
density = ImageData(np.array([[0.1, 1.0], [10.0, 100.0]]))
velocity = ImageData(np.array([[-120., -30.], [0., 95.]]), units="km s^-1")
grid = viz.panels(
    {"column": density, "v.los": velocity},
    styles={
        "column": MapStyle(cmap=colors.density, norm="log", vmin=0.1, vmax=100),
        "v.los": MapStyle(cmap=colors.velocity, vmin=-120, vmax=120),
    },
)
grid["column"].text("A", color=colors.accent)
assert paper.velocity == "RdBu_r" and colors.velocity == "sauron"
print(cmaps.cmap_info(colors.velocity))
print(list(cmaps.CMAPS))
```

配色对象不可变，局部调整可以使用上例中的 `replace`。单图使用 `density.display.draw(cmap=colors.density, log=True)`，交互视图使用 `viewer.set_colormap(colors.velocity, scale="symmetric", limits=(-120, 120))`。双变量图 `viz.bivariate(density, velocity, cmap=colors.velocity, xscale="log", yscale="symmetric")` 用亮度表示密度，用色相表示速度。单位、归一化方式和上下限随具体测量指定。比较同一物理量时应保持这些设置一致。

[cmaps.py](../pynbodyext/plot/image/cmaps.py) 集中管理只读目录和色图解析。目录记录原始设计的来源，反向名称可查到同一条记录。其他已注册的 Matplotlib 色图同样可用，目录只收录精选色图。自定义色图可用 `cmaps.register_cmap` 注册，再读取配置或回放。请使用独立名称，在 JSON 旁记录来源。程序不会自动读取配置文件，也不会改动 Matplotlib 默认配色。

## 运行示例

[cmyt][cmyt] 由 `image` 可选依赖提供。在本仓库开发环境中可以用 `uv sync --all-packages --all-extras` 安装。其余色图只需要核心包。首次使用 `cmaps.get_cmap("cmyt.arbre")` 会加载色图库，返回值可直接传给 Matplotlib 的 `cmap`。缺少依赖时会提示安装方法。

```sh
uv run --no-sync python -X utf8 examples/viz_colors.py --output .cache/colors.png
uv run --no-sync python -X utf8 examples/viz_explore.py --colors examples/colors.json --output disc.png --recipe view.json
uv run --no-sync python -X utf8 examples/viz_explore.py --colors examples/colors.json --replay view.json --output replay.png
```

[配色对比图](../examples/viz_colors.py)使用同一张合成星系盘和相同的对数密度范围。[交互示例](../examples/viz_explore.py)和 [AREPO 脚本](../examples/viz_arepo.py)省略 `--colors` 时均沿用原有配色。回放时，查看器保留录制的速度色图和范围。面密度视图会单独重建，因此要再次传入同一份配色文件。录制文件保存色图名称，回放环境也需要提供对应色图。

[green]: https://arxiv.org/abs/1108.5083
[arepo]: https://github.com/dnelson/ArepoVTK/blob/10b14c15fd864f01fcf1f3af893f8c740163f61f/colortables/cubehelix_1.tbl#L1
[cut]: https://github.com/dnelson/ArepoVTK/blob/10b14c15fd864f01fcf1f3af893f8c740163f61f/colortables/cubehelix_1_50.tbl#L1
[plotbin]: https://pypi.org/project/plotbin/
[twilight]: https://github.com/bastibe/twilight
[topsy]: https://github.com/pynbody/topsy/blob/3dde7ae77d79d54ebe83616d2d20135d34f00b04/src/topsy/config.py#L2
[yt]: https://github.com/yt-project/yt/blob/642a8cfd0a2db6d709092236b5760e4f5620dd23/yt/config.py#L44
[cmyt]: https://github.com/yt-project/cmyt
[arbre]: https://github.com/yt-project/cmyt/blob/v2.0.4/cmyt/colormaps/arbre.py
[dusk]: https://github.com/yt-project/cmyt/blob/v2.0.4/cmyt/colormaps/dusk.py
[kelp]: https://github.com/yt-project/cmyt/blob/v2.0.4/cmyt/colormaps/kelp.py
[xray]: https://github.com/yt-project/cmyt/blob/v2.0.4/cmyt/colormaps/xray.py
[viridis]: https://bids.github.io/colormap/
[cividis]: https://doi.org/10.1371/journal.pone.0199239
[brewer]: https://colorbrewer2.org/
