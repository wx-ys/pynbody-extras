"""Measure three synthetic gas volumes while moving the camera.

Run `uv run --no-sync python examples/viz_timeline.py --output timeline.png`.
The analytic fields illustrate sampling and do not solve gas dynamics.
"""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from pynbody.array import SimArray

from pynbodyext import viz


def model(time: float, n: int = 96) -> viz.Scene:
    """Generate aligned physical fields at one time in Myr."""
    edge = np.linspace(-10, 10, n + 1)
    u = 0.5 * (edge[1:] + edge[:-1])
    x, y, z = np.ix_(u, u, u)
    r = np.hypot(x, y)
    phase = np.arctan2(y, x) - 1.7 * np.log(r + 0.3) - time / 65
    arms = (0.5 + 0.5 * np.cos(2 * phase)) ** 4
    disk = np.exp(-r / 2.8 - (z / 0.48) ** 2) * (0.05 + 2 * arms)
    # A smooth bipolar component grows above and below the disk.
    height = 1.0 + time / 32
    lobes = np.exp(-(((np.abs(z) - height) / 1.1) ** 2) - (r / (0.45 + 0.33 * np.abs(z))) ** 2)
    density = 1e7 * (disk + 0.18 * lobes)
    temperature = 1e4 + 1.8e6 * lobes / (0.3 + lobes + 10 * disk)
    return viz.scene(
        {"rho": density, "temp": temperature}, edges=(edge,) * 3, units={"rho": "Msol kpc^-3", "temp": "K"}
    )


def run(output: Path, width: int = 240) -> None:
    """Compare physical observations with a denser stream of display frames."""
    series = viz.VolumeSequence((f"{t} Myr", partial(model, t)) for t in (0, 40, 100))
    start = viz.Camera((0, 0, 0), (0, 0, 1), (16, 10), 18, (width, width * 5 // 8))
    path = viz.CameraPath.orbit(start, frames=5, axis=(1, 0, 0), sweep=82, endpoint=True)
    timeline = series.timeline(path, times=SimArray([0, 20, 40, 70, 100], "Myr"))
    transfer = viz.TransferFunction()
    for peak, colour in ((1e4, "#ee9d52"), (1e5, "#ede0e2"), (1e6, "#4abfff")):
        transfer = transfer.gaussian(
            "temp",
            center=f"{peak} K",
            sigma=0.42,
            log=True,
            color=colour,
            weight_field="rho",
            reference="1e7 Msol kpc^-3",
        )
    request = (
        viz.view(start).integral("rho", name="column").mean("temp", weight="rho", name="temperature").render(transfer)
    )
    # This small preview retains only the measured outputs for comparison.
    measured = {sample.source_indices[0]: obs for sample, obs in viz.observe_timeline(timeline, request)}
    ink, muted = "#eef5f5", "#b0c3d3"
    fig = Figure(figsize=(12.8, 9), facecolor="#0c1621")
    FigureCanvasAgg(fig)
    fig.text(0.04, 0.946, "A moving view of a synthetic gas disk", size=20, color=ink, weight="bold")
    fig.text(0.96, 0.948, "16 × 10 kpc     /     18 kpc depth", size=11, color=muted, ha="right")
    fig.text(0.04, 0.899, "Physical maps at the three supplied epochs", size=12, color=ink)
    for row, (name, label, cmap, lo, hi) in enumerate(
        (
            ("column", r"Gas column  [$M_\odot$ pc$^{-2}$]", "magma", 0.05, 40),
            ("temperature", "Density-weighted temperature  [K]", "viridis", 1e4, 2e6),
        )
    ):
        bottom = 0.615 - row * 0.25
        for col, time in enumerate((0, 40, 100)):
            image = measured[col].image(name)
            data = image.data * (image.units.ratio("Msol pc^-2") if row == 0 else 1)
            ax = fig.add_axes((0.04 + col * 0.287, bottom, 0.278, 0.248))
            artist = ax.imshow(data, origin="lower", cmap=cmap, norm=LogNorm(lo, hi), interpolation="nearest")
            ax.set_axis_off()
            if row == 0:
                ax.set_title(f"{time} Myr", color=muted, loc="left", fontsize=10, pad=6)
        bar = fig.colorbar(artist, cax=fig.add_axes((0.907, bottom + 0.02, 0.009, 0.21)))
        bar.set_label(label, color=ink, fontsize=9)
        bar.ax.tick_params(colors=muted, labelsize=8, which="both")
        bar.outline.set_visible(False)
    fig.text(0.04, 0.31, "Linear RGB rendered at each camera pose", color=ink, size=12)
    for index, frame in enumerate(timeline.render(transfer)):
        ax = fig.add_axes((0.04 + index * 0.186, 0.1, 0.177, 0.162))
        ax.imshow(frame.to_rgb(white=3.2, softening=0.03), origin="lower")
        ax.set_axis_off()
        tag = "snapshot" if frame.is_snapshot else "display blend"
        ax.set_title(f"{float(frame.time.in_units('Myr')):.0f} Myr   ·   {tag}", color=muted, loc="left", fontsize=9)
        if frame.is_snapshot:
            expected = measured[frame.source_indices[0]].to_frame()
            np.testing.assert_allclose(frame.rgb, expected.rgb)
    fig.text(
        0.04,
        0.049,
        "Orange traces cool gas. Blue traces hot gas. Blends mix light from two epochs at a single pose.",
        color=muted,
        size=10,
    )
    fig.savefig(output, dpi=132)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("timeline.png"))
    run(parser.parse_args().output)
