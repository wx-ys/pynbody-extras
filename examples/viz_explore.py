"""Rotate a synthetic gas disc in two linked views and replay its velocity map."""

import codecs
import locale
import sys
from argparse import ArgumentParser
from pathlib import Path

# pynbody 2.8 reads its UTF-8 default_config.ini with Python's default encoding.
# Enable UTF-8 before importing it, only for this command and its arguments.
if __name__ == "__main__" and not sys.flags.utf8_mode and codecs.lookup(locale.getencoding()).name != "utf-8":
    import subprocess

    raise SystemExit(subprocess.call([sys.executable, "-X", "utf8", __file__, *sys.argv[1:]]))

import numpy as np

from pynbodyext import viz
from pynbodyext.plot.image.cmaps import ColorScheme


def disc():
    """An idealized spiral with a flat outer rotation curve in a finite cube."""
    edges = np.linspace(-15.15, 15.15, 102)
    axis = (edges[:-1] + edges[1:]) / 2
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij", sparse=True)
    r = np.hypot(x, y)
    phase = 2 * np.arctan2(y, x) - 5 * np.log1p(r / 2.5)
    height = 0.43 + 0.035 * r
    arms = 0.45 + 1.7 * np.exp(2.3 * (np.cos(phase) - 1))
    density = 1.65e8 * np.exp(-r / 3.75 - 0.5 * (z / height) ** 2) * arms
    density /= np.sqrt(2 * np.pi) * height * (1 + np.exp((r - 11) / 0.42))
    omega = 198 / np.sqrt(r**2 + 2.3**2)
    gas = viz.grid(
        {
            "rho": density,
            "vx": np.broadcast_to(-omega * y, density.shape),
            "vy": np.broadcast_to(omega * x + 5 * np.sin(phase), density.shape),
            "vz": 31 * np.cos(phase + 0.6) * np.exp(-r / 12) + 7 * np.tanh(z),
        },
        axes=("x", "y", "z"),
        edges=(edges, edges, edges),
        units={"rho": "Msol kpc^-3", "vx": "km s^-1", "vy": "km s^-1", "vz": "km s^-1"},
    )
    return viz.scene(gas)


def viewers(source, *, resolution=201, replay=None, colors: ColorScheme | None = None):
    """Use independent requests so the two windows measure only their own fields."""
    if colors is None:
        colors = ColorScheme(density="inferno", velocity="RdBu_r")
    cam = viz.Camera((0, 0, 0), (0, 0, 1), 25.2, 27.5, resolution)
    if replay is None:
        request = viz.view(cam).vector("v", components=("vx", "vy", "vz"))
        motion = viz.explore(
            source,
            request.mean("v.los", weight="rho", name="Mean velocity").std("v.los", weight="rho", name="Dispersion"),
            preview_size=48,
        )
        motion.set_colormap(colors.velocity, scale="symmetric", limits=(-200, 200))
        motion.record()
        motion.bookmark("face-on")
        motion.rotate(0, -55)
        motion.bookmark("inclined")
    else:
        motion = viz.replay(replay, source=source)
    column = viz.explore(source, viz.view(motion.camera).integral("rho", name="Surface density"), preview_size=48)
    column.set_colormap(colors.density, scale="log", limits=(1e6, 4e8))
    viz.link(motion, column)
    return column, motion


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=201)
    parser.add_argument("--output", type=Path, help="Save a complete figure instead of opening a window")
    parser.add_argument("--recipe", type=Path, help="Write the velocity session as JSON")
    parser.add_argument("--replay", type=Path, help="Reopen an earlier velocity session")
    parser.add_argument("--colors", type=ColorScheme.from_json, metavar="FILE", help="JSON colours for new views")
    args = parser.parse_args()
    if args.output:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = disc()
    column, motion = viewers(source, resolution=args.resolution, replay=args.replay, colors=args.colors)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
    for ax, viewer in zip(axes, (column, motion), strict=True):
        if args.output:
            viewer.refine()
        viewer.show(ax=ax)
        ax.set(xlabel="Horizontal [kpc]", ylabel="Vertical [kpc]")
    if args.output:
        fig.savefig(args.output, dpi=150)
    else:
        plt.show()
    motion.stop()
    if args.recipe:
        settings = motion.export_recipe(args.recipe)
        restored = viz.replay(settings, source=source)
        original = motion.observe()
        repeated = restored.observe()
        for field in original.images:
            np.testing.assert_allclose(original.image(field).data, repeated.image(field).data, equal_nan=True)
    column.disconnect()
    motion.disconnect()
    plt.close(fig)


if __name__ == "__main__":
    main()
