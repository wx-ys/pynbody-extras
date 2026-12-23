"""Observe a synthetic gas disc at two epochs and resample one spiral arm.

Run from the repository root with no snapshot or data download.

    uv run --no-sync python -X utf8 examples/imaging_panels.py --output-dir .cache/adr056/plots
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter

from pynbodyext import viz
from pynbodyext.plot.panels import draw

BACKGROUND = "#0b1323"
INK = "#f1f5fc"
MUTED = "#afc3da"
GAS = {
    "cmap": LinearSegmentedColormap.from_list(
        "gas", [BACKGROUND, "#233963", "#78496f", "#d35f69", "#ffad62", "#fff1bc"]
    ),
    "norm": "log",
    "vmin": 0.1,
    "vmax": 1000,
    "bad": BACKGROUND,
}
SPEED = {"cmap": "RdBu_r", "vmin": -120, "vmax": 120, "bad": BACKGROUND}
SURFACE_UNIT = "Msol pc^-2"
SURFACE_LABEL = r"Gas surface density  [$M_\odot$ pc$^{-2}$]"


def disc(time_myr):
    """Place two logarithmic arms and a compact knot in an analytic rotating disc."""
    edges = np.linspace(-12, 12, 481)  # 50 pc in the disc plane
    height = np.linspace(-0.8, 0.8, 11)
    xy = (edges[:-1] + edges[1:]) / 2
    x, y, z = np.meshgrid(xy, xy, (height[:-1] + height[1:]) / 2, indexing="ij", sparse=True)
    r = np.hypot(x, y)
    angle = 0.022 * time_myr
    phase = np.arctan2(y, x) - angle - 3.5 * np.log((r + 1.4) / 6.8)
    arms = np.exp(6 * (np.cos(2 * phase) - 1))
    knot = 5.4 * np.array([np.cos(angle), np.sin(angle), 0])
    distance = np.hypot(x - knot[0], y - knot[1])

    # Use a prescribed pattern speed and clumps on several spatial scales.
    rng = np.random.default_rng(42 + time_myr)
    texture = np.zeros_like(r)
    for scale in (0.8, 2.5, 8):
        noise = gaussian_filter(rng.normal(size=r.shape), scale)
        texture += noise / noise.std()
    surface = np.exp(-r / 2.9 + 0.42 * texture) * (14 + 470 * arms)
    surface += 900 * np.exp(-r / 0.5) + 450 * np.exp(-0.5 * (distance / 0.17) ** 2)
    surface /= 1 + np.exp((r - 10.2) / 0.36)
    surface[r > 10.6] = 0
    h = 0.12 + 0.007 * r
    rho = 1e6 * surface * np.exp(-0.5 * (z / h) ** 2) / (np.sqrt(2 * np.pi) * h)
    omega = (202 + 25 * np.sin(2 * phase)) / np.sqrt(1.7**2 + r**2)
    grid = viz.grid(
        {
            "rho": rho,
            "vx": np.broadcast_to(-omega * y, rho.shape),
            "vy": np.broadcast_to(omega * x, rho.shape),
            "vz": 12 * np.sin(2 * phase) + 4 * texture + 5 * z,
        },
        edges=(edges, edges, height),
        units={"rho": "Msol kpc^-3", "vx": "km s^-1", "vy": "km s^-1", "vz": "km s^-1"},
    )
    return viz.scene(grid), knot


def camera(resolution):
    """Tilt the disc by 30 degrees and turn its projected major axis by 24 degrees."""
    inc, pa = np.deg2rad([30, 24])
    normal = (0, np.sin(inc), np.cos(inc))
    north = (np.sin(pa), np.cos(pa) * np.cos(inc), -np.cos(pa) * np.sin(inc))
    return viz.Camera((0, 0, 0), normal, 24, 24, resolution, north=north)


def epochs(output):
    cam = camera(360)
    request = (
        viz.view(cam)
        .vector("v", components=("vx", "vy", "vz"))
        .integral("rho", name="density")
        .mean("v.los", weight="rho", name="velocity")
    )
    images, centres = {}, {}
    for t in (0, 40):
        scene, knot = disc(t)
        obs = scene.observe(request)
        images[f"s{t}"] = obs.image("density")
        images[f"v{t}"] = obs.image("velocity")
        centres[t] = (knot @ cam.horizontal, knot @ cam.vertical)

    # Each scale is fitted once. The plot layer receives measured images only.
    fig = Figure(figsize=(11.5, 10), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.14, h_pad=0.18)
    grid = draw(
        images,
        axes=dict(zip(images, fig.subplots(2, 2).flat, strict=True)),
        scale_groups=[("s0", "s40"), ("v0", "v40")],
        styles={"s0": GAS, "v0": SPEED},
        units={"s0": SURFACE_UNIT, "v0": "km s^-1"},
    )
    fig.suptitle("Gas in a rotating spiral disc", size=20, weight="bold")
    for t in centres:
        for key, label in (("s", "Surface density"), ("v", "Mean line-of-sight velocity")):
            panel = grid[f"{key}{t}"]
            panel.labels(x="x  [kpc]" if t else "", y="y  [kpc]" if key == "s" else "", title=label if not t else "")
            panel.ticks(direction="in", top=True, right=True, labelbottom=bool(t), labelleft=key == "s")
            panel.text(f"{t} Myr", weight="bold", size=12)
            panel.aperture("0.9 kpc", center=centres[t], linewidth=1.3, edgecolor=INK)
            panel.scalebar("5 kpc", size_vertical=0.1, borderpad=0.9)
    grid.colorbars["s0"].set_label(SURFACE_LABEL, labelpad=10)
    grid.colorbars["v0"].set_label(r"Density-weighted mean velocity  [km s$^{-1}$]", labelpad=10)
    fig.supxlabel("The circles follow one dense knot in the synthetic disc.", color=MUTED, size=11)
    fig.savefig(output, dpi=150)


def zoom(output):
    scene, _ = disc(0)
    request = viz.view(camera(96)).integral("rho", name="density")
    obs = scene.observe(request)
    roi = (2.5, 7.5, -0.5, 4.5)  # parent detector coordinates in kpc
    detail = scene.observe(request.subview(roi, resolution=(100, 100)))

    fig = Figure(figsize=(11.8, 7.8))
    main = fig.add_axes((0.065, 0.105, 0.52, 0.79))
    panel = viz.panels(obs, axes={"density": main}, style=GAS, unit=SURFACE_UNIT, colorbar=False)["density"]
    panel.labels(x="x  [kpc]", y="y  [kpc]", title="")
    panel.scalebar("5 kpc", size_vertical=0.1, borderpad=0.9)
    panel.artist.set_interpolation("nearest")
    fig.text(0.065, 0.94, "A closer look at one spiral arm", weight="bold", size=20)

    # The crop reuses the parent array. The new camera reports local positions
    # around its own origin, while the indicator stays in parent coordinates.
    crop = panel.inset(roi, ax=fig.add_axes((0.62, 0.545, 0.23, 0.35)), indicator=True)
    fine = panel.inset(roi, ax=fig.add_axes((0.62, 0.105, 0.23, 0.35)), detail=detail, indicator=True)
    # Keep one connector to each detail so no line crosses the selected patch.
    for child, corner, title in ((crop, 1, "Display zoom   ·   250 pc/pixel"), (fine, 0, "New rays   ·   50 pc/pixel")):
        mark = child.indicator
        rect, lines = mark if isinstance(mark, tuple) else (mark.rectangle, mark.connectors)
        rect.set(edgecolor=INK, alpha=0.7)
        for i, connector in enumerate(lines):
            connector.set(edgecolor=INK, alpha=0.7)
            connector.set_visible(i == corner)
        child.artist.set_interpolation("nearest")
        child.labels(title=title, x="", y="")
        child.ticks(bottom=False, left=False, labelbottom=False, labelleft=False)
        child.scalebar("1 kpc", size_vertical=0.03, borderpad=0.8)
    fig.colorbar(panel.artist, cax=fig.add_axes((0.89, 0.105, 0.014, 0.79)), label=SURFACE_LABEL)
    fig.savefig(output, dpi=150)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(".cache/imaging-panels"))
    directory = parser.parse_args().output_dir
    directory.mkdir(parents=True, exist_ok=True)
    with rc_context(
        {
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": BACKGROUND,
            "axes.edgecolor": "#455878",
            "axes.labelcolor": MUTED,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.titlepad": 10,
        }
    ):
        epochs(directory / "epochs.png")
        zoom(directory / "zoom.png")
