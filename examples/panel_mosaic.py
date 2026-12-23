"""Show one simulated gas disc and two crops with a shared horizontal colour bar.

Run from the repository root with no simulation download.

    uv run --no-sync python examples/panel_mosaic.py --output .cache/panel-mosaic/left-large.png
"""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

from pynbodyext import viz

if __package__:
    from . import imaging_panels as demo
else:
    import imaging_panels as demo


def paper_geometry(small=3.1, gap=0.16, bar=0.17):
    """Size square maps, gaps and the colour bar in inches."""
    # The large square spans both small squares and the gap between them.
    widths = (2 * small + gap, small)
    heights = (small, small, bar)
    side, top, bottom = 0.32, 0.18, 0.62
    width = sum(widths) + gap + 2 * side
    height = sum(heights) + 2 * gap + top + bottom
    # GridSpec uses figure fractions for margins and mean cell sizes for gaps.
    return (width, height), {
        "width_ratios": widths,
        "height_ratios": heights,
        "left": side / width,
        "right": 1 - side / width,
        "bottom": bottom / height,
        "top": 1 - top / height,
        "wspace": gap / mean(widths),
        "hspace": gap / mean(heights),
    }


@plt.rc_context(
    {
        "figure.facecolor": demo.BACKGROUND,
        "axes.facecolor": demo.BACKGROUND,
        "axes.edgecolor": "#405371",
        "text.color": demo.INK,
        "axes.labelcolor": demo.MUTED,
        "xtick.color": demo.MUTED,
        "ytick.color": demo.MUTED,
    }
)
def plot(obs: viz.Observation) -> viz.PanelGrid:
    """Use three viewports on the same measured column density."""
    figsize, geometry = paper_geometry()
    grid = viz.panels(
        obs,
        mosaic=[["main", "A"], ["main", "B"], ["cb", "cb"]],
        fields={"main": "density", "A": "density", "B": "density"},
        figsize=figsize,
        gridspec_kw=geometry,
        shared=True,
        cbar_axes={"main": "cb"},
        style=demo.GAS,
        unit=demo.SURFACE_UNIT,
    )
    grid.colorbars["main"].set_label(demo.SURFACE_LABEL)
    for key, ax in grid.axes.items():
        ax.set(title="", xlabel="", ylabel="", xticks=[], yticks=[])
        grid[key].artist.set_interpolation("nearest")

    main = grid["main"]
    main.text("Gas surface density", size=15, weight="bold")
    main.scalebar("5 kpc", size_vertical=0.10, borderpad=1.1)

    # Only the visible detector limits change. No new rays are traced.
    for key, region, color in (("A", (2.0, 8.0, -0.8, 5.2), "#9be4ff"), ("B", (-8.0, -2.0, -5.2, 0.8), "#ffe5a6")):
        x0, x1, y0, y1 = region
        main.box(region, edgecolor=color, linewidth=1.3)
        tag = {
            "size": 12,
            "weight": "bold",
            "color": color,
            "bbox": {"boxstyle": "round,pad=0.28", "fc": demo.BACKGROUND, "ec": color},
        }
        main.text(key, at=(x0, y1), coords="data", ha="center", va="center", **tag)
        child = grid[key]
        child.ax.set(xlim=(x0, x1), ylim=(y0, y1))
        child.text(key, at=(0.067, 0.94), **tag)
        child.scalebar("1 kpc", size_vertical=0.035, borderpad=0.8)
        for spine in child.ax.spines.values():
            spine.set_edgecolor(color)
    return grid


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".cache/panel-mosaic/left-large.png"))
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    scene, _ = demo.disc(0)
    observation = scene.observe(viz.view(demo.camera(480)).integral("rho", name="density"))
    figure = plot(observation).figure
    figure.savefig(output, dpi=140)
    plt.close(figure)
