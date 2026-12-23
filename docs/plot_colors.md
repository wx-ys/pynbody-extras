# Choose colours for astronomy plots

[简体中文](plot_colors.zh-CN.md) · [Image operations](../pynbodyext/plot/image/README.md) · [Explorer](interactive_observations.md)

## Pick the map to match the field

| Field | Suggested map | Source and interpretation |
| --- | --- | --- |
| Surface density or intensity | `arepo_cubehelix` | [D. A. Green (2011)][green], sampled with [Dylan Nelson's ArepoVTK parameters][arepo]. The low end is black. |
| Density on a dark canvas | `arepo_cubehelix_50` | [ArepoVTK's shorter table][cut] starts at blue-grey. It omits the first 50 colours, keeping all measured pixels. |
| Gas density | `cmyt.arbre`, `cmyt.dusk`, `cmyt.kelp` | [yt's default][yt] is [Nathan Goldbaum's arbre][arbre]. [Cameron Hummels' dusk][dusk] has a near-black low end. [John ZuHone's kelp][kelp] is another sequential option. |
| Line-of-sight velocity | `sauron` | Michele Cappellari and Eric Emsellem, Leiden, 10 July 2001. The 11 control points follow [plotbin][plotbin] (`sauron_colormap.py`). Use symmetric linear limits to put zero at the green midpoint. |
| Signed residual | `RdBu_r` | [Cynthia Brewer, ColorBrewer][brewer] via Matplotlib. Use a neutral centre at zero. |
| Phase or azimuth | `twilight_shifted` | Matplotlib's shifted [Twilight by Bastian Bechtold][twilight], also the [Topsy default][topsy]. Fix the limits to a full period, for example −180° to 180°. |
| Temperature, density or dispersion | `inferno`, `magma`, `viridis` | [Stéfan van der Walt and Nathaniel Smith][viridis] via Matplotlib. Dispersion is nonnegative. |
| Depth | `cividis` | [Nuñez, Anderton and Renslow (2018)][cividis] via Matplotlib. Fix the range to the camera depth when comparing views. |
| X-ray surface brightness | `inferno` or `cmyt.xray` | [yt's variant][xray] of a palette used by Maxim Markevitch maps the lowest 13.6% of the normalized scale to black. Choose `inferno` to distinguish faint structure there. |

The two Cubehelix maps use start 2, rotations 1.5, hue 1 and gamma 0.75. The implementation evaluates Green's formula, rounds RGB to 8 bits and retains 256 or 206 entries. Append `_r` to reverse any map above. `vel_cmap` and `vel_cmap_r` remain Python aliases for the two SAURON objects.

## Keep a project palette

Copy [colors.json](../examples/colors.json) into your project. A UTF-8 JSON object may override just a few fields, such as `{"density":"cmyt.dusk","accent":"gold"}`. Omitted fields keep the defaults of `ColorScheme()`. Unknown keys or names fail at load time. The dark background, foreground and muted text follow the [AREPO example](../examples/viz_arepo.py). The accent comes from the [mesh example](../examples/viz_mesh.py).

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

The scheme is immutable. Pass a name explicitly to `density.display.draw(cmap=colors.density, log=True)` or `viewer.set_colormap(colors.velocity, scale="symmetric", limits=(-120, 120))`. For a two-variable view, `viz.bivariate(density, velocity, cmap=colors.velocity, xscale="log", yscale="symmetric")` maps density to brightness and velocity to hue. Keep units, normalization and limits with the measurement. Reuse them across comparable panels.

[cmaps.py](../pynbodyext/plot/image/cmaps.py) owns the read-only catalogue and the resolver. The catalogue describes the original designs, including their reversed names. Other registered Matplotlib maps also work, but have no entry in this catalogue. Register your own map with `cmaps.register_cmap` before loading a scheme or replaying a recording that names it. Use a distinct name and record its source alongside the JSON. No file is read automatically and no Matplotlib defaults change.

## Run the examples

Install the `image` extra for [cmyt][cmyt], for example with `uv sync --all-packages --all-extras` in this development checkout. The other maps work with core alone. `cmaps.get_cmap("cmyt.arbre")` loads the provider on first use and also works as a direct Matplotlib `cmap` argument. A missing provider raises an installation hint.

```sh
uv run --no-sync python -X utf8 examples/viz_colors.py --output .cache/colors.png
uv run --no-sync python -X utf8 examples/viz_explore.py --colors examples/colors.json --output disc.png --recipe view.json
uv run --no-sync python -X utf8 examples/viz_explore.py --colors examples/colors.json --replay view.json --output replay.png
```

[The comparison](../examples/viz_colors.py) uses one synthetic disc and identical logarithmic density limits. The [explorer](../examples/viz_explore.py) and [AREPO script](../examples/viz_arepo.py) keep their previous colours when `--colors` is absent. On replay, the explorer preserves the saved velocity palette and limits. Supply the same file again for the independently rebuilt density view. Recordings store names, so the corresponding maps must be available on the replay machine.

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
