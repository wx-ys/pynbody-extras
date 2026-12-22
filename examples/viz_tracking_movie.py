"""Make a fixed and a tracking camera movie of a synthetic three-dimensional spiral.

Run with the project interpreter in the repository root. An ffmpeg executable
must be on PATH. Each synthetic snapshot is a separate analytic density field.
"""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from pynbodyext import viz
from pynbodyext.sublink import SubLinkTree


def position(i):
    u = i / 120
    return (-5 * np.cos(np.pi * u), -1.5 * np.cos(2 * np.pi * u), 0.0)


def field(i):
    x, y, _ = position(i)
    # Fine physical cells around a moving center in the global frame.
    a = np.linspace(-5, 5, 401)
    z = np.linspace(-0.8, 0.8, 9)
    xx = (a[1:] + a[:-1])[:, None] * 0.5
    yy = (a[1:] + a[:-1])[None, :] * 0.5 / 0.74
    r = np.hypot(xx, yy)
    phase = 2 * np.arctan2(yy, xx) - 4.8 * np.log1p(r) - i * 0.048
    arms = np.exp(3.3 * (np.cos(phase) - 1))
    rho = 95 * np.exp(-r / 1.08) * (0.18 + arms) + 180 * np.exp(-r * r / 0.12)
    rho *= np.clip((4.1 - r) / 0.8, 0, 1)
    zz = (z[1:] + z[:-1]) * 0.5
    volume = rho[:, :, None] * np.exp(-0.5 * (zz / 0.19) ** 2)
    return viz.grid(volume, edges=(a + x, a + y, z))


def run(output: Path) -> None:
    """Stream the measured scene at each epoch into two aligned views."""
    ids = np.arange(121)
    tree = SubLinkTree.read(
        {
            "SubhaloID": (ids + 100).tolist(),
            "SnapNum": (120 - ids).tolist(),
            "SubfindID": (ids % 5).tolist(),
            "DescendantID": [-1] + (ids[:-1] + 100).tolist(),
            "FirstProgenitorID": (ids[1:] + 100).tolist() + [-1],
        }
    )
    track = viz.GalaxyTrack.from_sublink(
        tree, (120, 0), centers=lambda key: position(key[0]), times={i: i / 1000 for i in ids}
    )
    fixed = viz.Camera((0, 0, 0), (0, 0, 1), (20, 12), 2, (400, 240))
    lens = viz.Camera((0, 0, 0), (0, 0, 1), (10, 6), 2, (400, 240))
    movie = track.timeline(lens, {i: partial(field, i) for i in ids})
    fig = Figure(figsize=(12.8, 6), dpi=100, facecolor="#101521")
    FigureCanvasAgg(fig)
    ink, teal = "#f4f7fa", "#73edce"
    fig.text(0.04, 0.889, "Following a synthetic spiral disk", color=ink, weight="bold", size=22)
    tick = fig.text(0.96, 0.895, "", ha="right", color=teal, size=14)
    artists = []
    for x, label, width in [
        (0.04, "Fixed view    /    20 × 12 kpc", 20),
        (0.515, "SubLink tracking    /    10 × 6 kpc", 10),
    ]:
        ax = fig.add_axes([x, 0.187, 0.445, 0.57])
        ax.set(xticks=[], yticks=[], facecolor="#000004")
        ax.set_title(label, loc="left", size=13, color=ink, pad=10)
        ax.spines[:].set_color("#343e55")
        artists.append(
            ax.imshow(
                np.ones((240, 400)),
                cmap="magma",
                norm=LogNorm(0.5, 100),
                interpolation="bilinear",
                origin="lower",
                extent=(-width / 2, width / 2, -width * 0.3, width * 0.3),
            )
        )
    window = Rectangle((-5, -3), 10, 6, fill=False, ec=teal, lw=1.3)
    artists[0].axes.add_patch(window)
    fig.text(0.04, 0.077, "Projected density   /   arbitrary units", size=11, color=ink)
    cax = fig.add_axes([0.38, 0.081, 0.58, 0.021])
    bar = fig.colorbar(artists[1], cax=cax, orientation="horizontal", ticks=[0.5, 1, 3, 10, 30, 100], format="%g")
    bar.outline.set_visible(False)
    cax.tick_params(colors=ink, labelsize=9)
    writer = FFMpegWriter(
        fps=24,
        codec="libx264",
        extra_args=["-crf", "16", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    with writer.saving(fig, output, 100):
        for i, (sample, source) in enumerate(movie.snapshots()):
            x, y, _ = sample.camera.center
            window.set_xy((x - 5, y - 3))
            tick.set_text(f"Snapshot {i:03d}     •     {float(sample.time.in_units('Myr')):.0f} Myr")
            for art, cam in zip(artists, (fixed, sample.camera), strict=True):
                art.set_data(source.project(cam).data)
            writer.grab_frame()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new file.")
    run(args.output)
