"""Show four maps of one box with independent inset colour bars.

Run without a download or pass a TNG-style snapshot prefix with --snapshot.

    uv run --no-sync python examples/box_plot.py --output .cache/partition/box.png
"""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patheffects as effects

from pynbodyext import viz

if __package__:
    from ._box_maps import measure, read, save, synthetic
else:
    from _box_maps import measure, read, save, synthetic

# Read from top to bottom. D and G show dark matter and gas surface densities.
# T and B show mass-weighted temperature and magnetic field strength.
REGIONS = ["DDDD", "DGGD", "TGGB", "TTBB"]
STYLES = {
    "D": {"norm": "log", "cmap": "twilight", "vmin": 5e4, "vmax": 1e9},
    "G": {"norm": "log", "cmap": "terrain_r", "vmin": 5e4, "vmax": 1e9},
    "T": {"norm": "log", "cmap": "gist_heat_r", "vmin": 2e4, "vmax": 4e7},
    "B": {"norm": "log", "cmap": "cubehelix_r", "vmin": 5e-14, "vmax": 1.5e-5},
}
SIGMA = r"\ [M_\odot\,\mathrm{ckpc}^{-2}]$"
# Bounds in axes fractions, label, major ticks and bar extensions.
BARS = {
    "D": ((0.755, 0.905, 0.215, 0.012), r"$\Sigma_{\rm DM}" + SIGMA, (1e5, 1e7, 1e9), "both"),
    "G": ((0.510, 0.655, 0.215, 0.012), r"$\Sigma_{\rm gas}" + SIGMA, (1e5, 1e7, 1e9), "both"),
    "T": ((0.024, 0.402, 0.202, 0.012), r"$T\ [\mathrm{K}]$", (1e5, 1e6, 1e7), "both"),
    "B": ((0.778, 0.402, 0.191, 0.012), r"$|B|\ [\mathrm{G}\,h/a^2]$", (1e-13, 1e-9, 1e-5), "neither"),
}


def plot(maps, z, gyr):
    """Partition one detector and label the epoch in its lower corners."""
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    fig.subplots_adjust(left=0.105, right=0.982, bottom=0.105, top=0.982)
    view = viz.partition(maps, regions=REGIONS, styles=STYLES, ax=ax)
    for key, (bounds, label, ticks, extend) in BARS.items():
        cb = view.colorbar(key, bounds=bounds, location="top", ticks=ticks, extend=extend)
        ink, edge = ("white", "#19274a") if key == "D" else ("#17161b", "white")
        cb.ax.tick_params(labelsize=7, width=0.6, length=2.5, pad=1.4, colors=ink)
        cb.minorticks_off()
        cb.outline.set(linewidth=0.65, edgecolor=ink)
        cb.set_label(label, fontsize=8, labelpad=2, color=ink)
        for text in [cb.ax.xaxis.label, *cb.ax.get_xticklabels()]:
            text.set_path_effects([effects.withStroke(linewidth=1.45, foreground=edge, alpha=0.78)])

    view.labels(x=r"$X\ [\mathrm{cMpc}/h]$", y=r"$Y\ [\mathrm{cMpc}/h]$")
    view.ticks(labelsize=9, direction="out", length=4)
    for x, label, align in ((0.02, rf"$z = {z:.2f}$", "left"), (0.98, f"{gyr:.2f} Gyr", "right")):
        view.text(
            label,
            at=(x, 0.019),
            va="bottom",
            ha=align,
            fontsize=10,
            color="black",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 2.2},
        )
    return fig, view


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--snapshot", type=Path, help="Snapshot prefix such as output/snapdir_099/snap_099")
    source.add_argument("--bundle", type=Path, help="Replay the four maps from an NPZ file")
    parser.add_argument("--resolution", type=int, help="Pixels per side (384 synthetic, 1000 from a snapshot)")
    parser.add_argument("--save-maps", type=Path, help="Save the new maps for reuse in partition_layouts.py")
    parser.add_argument("--output", type=Path, default=Path(".cache/partition/box.png"))
    parser.add_argument("--workers", type=int, help="Maximum independent SPH field jobs")
    parser.add_argument("--cache", type=Path, help="Directory for verified smoothing lengths")
    args = parser.parse_args()
    if (args.cache or args.workers is not None) and not args.snapshot:
        parser.error("--cache and --workers require --snapshot")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if args.bundle:
        if args.save_maps or args.resolution is not None:
            parser.error("--save-maps and --resolution apply only when generating maps")
        data = read(args.bundle)
    else:
        if args.resolution is not None and args.resolution < 4:
            parser.error("Use at least four pixels per side")
        data = (
            measure(args.snapshot, args.resolution or 1000, workers=args.workers, cache=args.cache)
            if args.snapshot
            else synthetic(args.resolution or 384)
        )
        if args.save_maps:
            save(args.save_maps, *data, snapshot=args.snapshot)
    fig, _ = plot(*data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)
