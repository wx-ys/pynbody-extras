"""Arrange six views from an entire box to a face-on galaxy, with no download.

    uv run --no-sync python examples/zoom_panels.py --output .cache/zoom/panels.png

For a TNG-style zoom-in snapshot, see --help and examples/README.md.
"""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pynbodyext import viz

if __package__:
    from ._zoom_maps import GALAXY_WIDTH, LENGTH, SURFACE, ZOOM_WIDTH, measure, read, save, synthetic
else:
    from _zoom_maps import GALAXY_WIDTH, LENGTH, SURFACE, ZOOM_WIDTH, measure, read, save, synthetic

MOSAIC = [
    ["box", "slab", "group", "group"],
    # The zoom and stellar group each span two rows and two columns.
    ["zoom", "zoom", "group", "group"],
    ["zoom", "zoom", "halo", "galaxy"],
]
INK = "#101827"


def square(center, width):
    x, y = center[:2]
    h = width / 2
    return (x - h, x + h, y - h, y + h)


def images(data):
    """Place the first five maps in box coordinates and the rotated galaxy in local kpc."""
    context = {"a": float(data["a"]), "h": float(data["h"])}
    axes = {"x_units": LENGTH, "y_units": LENGTH, "conversion_context": context}
    box = float(data["boxsize"])
    center, r = data["center"], float(data["radius"])
    whole = (0, box, 0, box)
    return {
        "box": viz.ImageData(data["box"], extent=whole, units=SURFACE, **axes),
        "slab": viz.ImageData(data["slab"], extent=whole, units=SURFACE, **axes),
        "zoom": viz.ImageData(data["zoom"], extent=square(data["region_center"], ZOOM_WIDTH), units=SURFACE, **axes),
        "halo": viz.ImageData(data["halo"], extent=square(center, 6 * r), units=SURFACE, **axes),
        "group": viz.RGBImage(data["group"], extent=square(center, 2 * r), **axes),
        "galaxy": viz.RGBImage(data["galaxy"], extent=square((0, 0), GALAXY_WIDTH), x_units="kpc", y_units="kpc"),
    }


def _connect(grid, data):
    x, y = data["region_center"][:2]
    dx, dy = data["region_size"][:2] / 2
    roi = (x - dx, x + dx, y - dy, y + dy)
    gold = "#ffbf5c"
    first = grid["slab"].box(roi, edgecolor=gold, linewidth=1.5)
    second = grid["zoom"].box(roi, edgecolor=gold, linewidth=1.5)
    arrows = {"linestyle": (0, (4, 3)), "arrowstyle": "-|>", "mutation_scale": 11, "linewidth": 1.15, "alpha": 0.9}
    grid.connect(first, second, mode="corners", color=gold, **arrows)

    r = float(data["radius"])
    center = data["center"][:2]
    outer = {"center": center, "linestyle": "--", "linewidth": 1.05}
    grid["zoom"].aperture(r, **outer)
    halo = grid["halo"].aperture(r, **outer)
    group = grid["group"]
    group_circle = group.aperture(r, **outer)
    inner = group.aperture(r / 8, center=center, edgecolor="#ff846b", linewidth=1.4, linestyle=":")
    grid.connect(halo, group_circle, mode="tangent", color="white", **arrows)
    group.ax.legend(
        [group_circle, inner],
        [r"$R_{200\rm m}$", r"$R_{200\rm m}/8$"],
        loc="lower right",
        labelcolor="white",
        facecolor="black",
        edgecolor="none",
        framealpha=0.72,
    )


def _annotate(grid, data):
    radius = float(data["radius"] * data["kpc"])
    # Keep the bar below half the 6 R200m width as the halo changes size.
    halo_bar = f"{5 * 10 ** np.floor(np.log10(0.6 * radius)):g} kpc"
    for key, length, label in [
        ("box", "20 a Mpc", "20 cMpc"),
        ("slab", "20 a Mpc", "20 cMpc"),
        ("zoom", "3 a Mpc", "3 cMpc"),
        ("halo", halo_bar, halo_bar),
        ("galaxy", "25 kpc", "25 kpc"),
    ]:
        panel = grid[key]
        loc = "upper left" if key in ("box", "slab") else "lower left"
        height = 0.005 * np.ptp(panel.ax.get_xlim())
        bar = panel.scalebar(length, loc=loc, size_vertical=height, frameon=True, borderpad=0.85, pad=0.32)
        bar.txt_label.set_text(label)
        bar.patch.set(facecolor="black", edgecolor="none", alpha=0.6)
    grid["zoom"].text(
        f"z = {float(data['z']):.2f}\n{float(data['gyr']):.2f} Gyr",
        at=(0.975, 0.025),
        ha="right",
        va="bottom",
        fontsize=11,
        bbox={"fc": "black", "ec": "none", "alpha": 0.65},
    )

    def mass(key):
        value = float(data[key])
        return f"{np.log10(value):.2f}" if value > 0 else "—"

    group = grid["group"]
    info = {"linespacing": 1.45, "bbox": {"fc": "black", "ec": "none", "alpha": 0.73}}
    group.text(
        rf"$R_{{200\rm m}} = {radius:.0f}$ kpc" + "\n" + r"$\log_{10}(M_{200\rm m}/M_\odot)$ = " + mass("m200"),
        at=(0.023, 0.975),
        **info,
    )
    group.text(
        "\n".join(
            [
                r"$\log_{10}(M_\star/M_\odot)$ = " + mass("m_star"),
                r"$\log_{10}(M_{\rm gas}/M_\odot)$ = " + mass("m_gas"),
                r"$\log_{10}(M_{\rm BH,dyn}/M_\odot)$ = " + mass("m_bh"),
            ]
        ),
        at=(0.977, 0.975),
        ha="right",
        **info,
    )


@plt.rc_context(
    {
        "figure.facecolor": INK,
        "axes.facecolor": "black",
        "axes.labelcolor": "white",
        "text.color": "white",
        "axes.labelsize": 12.5,
        "axes.titlesize": 12.5,
        "axes.titlepad": 10,
        "axes.labelpad": 10,
    }
)
def plot(data):
    """Return the Matplotlib figure and the six named Panel handles."""
    cell, gap, side, vertical = 3.55, 0.065, 0.08, 0.49
    width, height = 4 * cell + 3 * gap + 2 * side, 3 * cell + 2 * gap + 2 * vertical
    geometry = {
        "left": side / width,
        "right": 1 - side / width,
        "bottom": vertical / height,
        "top": 1 - vertical / height,
        "wspace": gap / cell,
        "hspace": gap / cell,
    }
    styles = {
        key: {"cmap": "twilight", "norm": "log", "vmin": 5e4 if key == "box" else 5e3, "vmax": 1e9}
        for key in ("box", "slab", "zoom", "halo")
    }
    grid = viz.panels(
        images(data), mosaic=MOSAIC, gridspec_kw=geometry, figsize=(width, height), styles=styles, colorbar=False
    )
    titles = {
        "box": "Synthetic box" if str(data["source"]) == "synthetic" else "TNG50 box",
        "slab": "Dark matter slice",
        "group": "Galaxy group  ·  stellar light",
    }
    captions = {"zoom": "Zoom-in region", "halo": "Dark matter halo", "galaxy": "Central galaxy  ·  face-on"}
    for key, ax in grid.axes.items():
        grid[key].artist.set_interpolation("nearest")
        grid[key].labels(title=titles.get(key, ""), x=captions.get(key, ""), y="")
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    _connect(grid, data)
    _annotate(grid, data)
    return grid.figure, grid


def main(argv=None):
    """Measure or replay the six maps and save one figure."""
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--snapshot", type=Path, help="TNG-style prefix such as output/snapdir_099/snap_099")
    source.add_argument("--bundle", type=Path, help="Replay six saved images and their geometry")
    parser.add_argument("--resolution", type=int, help="Pixels per side (384 synthetic, 1000 from a snapshot)")
    parser.add_argument(
        "--approximate", action="store_true", help="Use the earlier multilevel zoom, halo and stellar projections"
    )
    parser.add_argument("--save-maps", type=Path, help="Save new measurements for --bundle")
    parser.add_argument("--output", type=Path, default=Path(".cache/zoom/panels.png"))
    args = parser.parse_args(argv)
    if args.approximate and not args.snapshot:
        parser.error("--approximate requires --snapshot")
    if args.bundle:
        if args.save_maps or args.resolution is not None:
            parser.error("--save-maps and --resolution apply only when generating maps")
        data = read(args.bundle)
    else:
        if args.resolution is not None and args.resolution < 4:
            parser.error("Use at least four pixels per side")
        data = (
            measure(args.snapshot, args.resolution or 1000, approximate=args.approximate)
            if args.snapshot
            else synthetic(args.resolution or 384)
        )
        if args.save_maps:
            save(args.save_maps, data)
    fig, _ = plot(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
