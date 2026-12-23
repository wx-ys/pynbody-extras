"""Compare three partitions of the same four maps, with external colour bars.

uv run --no-sync python examples/partition_layouts.py --output .cache/partition/layouts.png
"""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pynbodyext import viz

if __package__:
    from . import box_plot as demo
else:
    import box_plot as demo


def compare(maps):
    """Change the region geometry while retaining all map values and scales."""
    field = maps["D"]
    x = field.x_centers[None, :]
    y = field.y_centers[:, None]
    radius = (field.extent[1] - field.extent[0]) / 4
    # Each label is already in image [y, x] order, with row zero at the bottom.
    labels = np.where(y >= 0, "D", np.where(x < 0, "T", "B"))
    labels[x**2 + y**2 <= radius**2] = "G"
    options = [
        ("A     Stepped regions", {"regions": demo.REGIONS}),
        ("B     Quadrants", {"regions": ["DG", "TB"]}),
        ("C     Circular centre", {"labels": labels}),
    ]
    fig = plt.figure(figsize=(12.2, 5.06), facecolor="white")
    grid = fig.add_gridspec(
        2, 1, height_ratios=(1, 0.034), hspace=0.16, left=0.025, right=0.975, top=0.915, bottom=0.112
    )
    panels = grid[0].subgridspec(1, 3, wspace=0.045)
    scales = grid[1].subgridspec(1, 4, wspace=0.24)
    views = []
    for i, (title, kwargs) in enumerate(options):
        ax = fig.add_subplot(panels[i])
        views.append(viz.partition(maps, ax=ax, styles=demo.STYLES, **kwargs))
        ax.set_title(title, loc="left", fontsize=11, color="#182942", weight="semibold", pad=7)
        ax.set_axis_off()
    # Each view uses the same fields and explicit scale limits.
    for i, (key, (_, label, ticks, extend)) in enumerate(demo.BARS.items()):
        bar = views[0].colorbar(key, cax=fig.add_subplot(scales[i]), location="bottom", ticks=ticks, extend=extend)
        bar.minorticks_off()
        bar.ax.tick_params(length=3, labelsize=8, pad=2, width=0.6)
        bar.outline.set_linewidth(0.6)
        bar.set_label(label, fontsize=9, labelpad=2)
    return fig, views


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="Reuse an NPZ file from box_plot.py")
    parser.add_argument("--output", type=Path, default=Path(".cache/partition/layouts.png"))
    args = parser.parse_args()
    maps, _, _ = demo.read(args.bundle) if args.bundle else demo.synthetic()
    fig, _ = compare(maps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=125, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
