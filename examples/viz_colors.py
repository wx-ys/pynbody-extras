"""Compare colour maps on a synthetic spiral disc, without a snapshot.

Install the image extra for the two cmyt maps, then run
`uv run --no-sync python -X utf8 examples/viz_colors.py --output .cache/colors.png`.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter

from pynbodyext.plot.image import cmaps


def spiral_disc():
    """Return projected surface density, line-of-sight velocity and disc azimuth."""
    # Deproject a 24 kpc field into the disc plane. The receding major axis
    # points 25 degrees counterclockwise from the horizontal.
    grid = (np.arange(512) + 0.5) * (24 / 512) - 12
    x, y = np.meshgrid(grid, grid)
    angle, inclination = np.deg2rad([25, 30])
    major = x * np.cos(angle) + y * np.sin(angle)
    minor = (y * np.cos(angle) - x * np.sin(angle)) / np.cos(inclination)
    radius = np.hypot(major, minor)
    azimuth = np.arctan2(minor, major)

    # Correlated fluctuations on several scales break up the two spiral arms.
    rng = np.random.default_rng(42)
    texture = np.zeros_like(radius)
    for sigma in (0.7, 2, 6, 18):
        noise = gaussian_filter(rng.normal(size=radius.shape), sigma)
        texture += noise / noise.std()
    distortion = gaussian_filter(rng.normal(size=radius.shape), 15)
    phase = azimuth - 3.2 * np.log1p(radius) + 0.12 * distortion / distortion.std()
    arms = np.cos(phase) ** 16
    disc = np.exp(-radius / 2.2) * (10 + 170 * arms) * np.exp(0.34 * texture)
    disc /= 1 + np.exp((radius - 10) / 0.7)
    nucleus = 800 * np.exp(-radius / 0.44)
    density = (disc + nucleus) / np.cos(inclination)

    # Circular rotation approaches 200 km/s. Only show angles and velocities
    # inside the disc, where the model assigns a tracer population.
    velocity = 200 * np.tanh(radius / 2) * np.sin(inclination) * np.cos(azimuth)
    outside = radius > 11.5
    return density, np.where(outside, np.nan, velocity), np.where(outside, np.nan, np.rad2deg(azimuth))


def draw(output: Path) -> None:
    """Use one logarithmic scale for all four views of the same density array."""
    colors = cmaps.ColorScheme()
    density, velocity, azimuth = spiral_disc()
    density_norm = LogNorm(0.01, 1000)
    density_panel = (density, density_norm, [0.01, 0.1, 1, 10, 100, 1000], r"Surface density  [$M_\odot$ pc$^{-2}$]")
    panels = [
        (colors.density, *density_panel),
        ("arepo_cubehelix_50", *density_panel),
        (colors.velocity, velocity, Normalize(-100, 100), [-100, -50, 0, 50, 100], "Line-of-sight velocity  [km/s]"),
        ("cmyt.arbre", *density_panel),
        ("cmyt.dusk", *density_panel),
        (colors.phase, azimuth, Normalize(-180, 180), [-180, -90, 0, 90, 180], "Disc azimuth  [degrees]"),
    ]

    fig = Figure(figsize=(13.2, 11.2), facecolor=colors.background)
    fig.text(0.04, 0.94, "Colour maps for a spiral disc", size=23, color=colors.foreground, weight="bold")
    fig.text(
        0.96,
        0.943,
        "Synthetic galaxy   ·   24 kpc across   ·   30° inclination",
        ha="right",
        size=12,
        color=colors.muted,
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.075, top=0.85, wspace=0.15, hspace=0.37)
    for ax, (name, data, norm, ticks, label) in zip(axes.flat, panels, strict=True):
        ax.set_axis_off()
        ax.set_title(name, loc="left", family="monospace", color=colors.accent, size=13, pad=8)
        ax.text(0, 1.105, label, transform=ax.transAxes, color=colors.foreground, size=13)
        artist = ax.imshow(data, origin="lower", cmap=cmaps.get_cmap(name), norm=norm, interpolation="nearest")
        bar = fig.colorbar(artist, cax=ax.inset_axes([0, -0.066, 1, 0.032]), orientation="horizontal", ticks=ticks)
        bar.outline.set_visible(False)
        bar.minorticks_off()
        bar.ax.tick_params(colors=colors.muted, length=3, labelsize=10)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".cache/colors.png"))
    try:
        draw(parser.parse_args().output)
    except ImportError as exc:
        parser.error(str(exc))
