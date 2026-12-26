"""Map gas kinematics in a periodic cosmological AREPO snapshot.

Supply one snapshot file or its split directory, a physical center in kpc
and a bulk peculiar velocity in km/s. The camera looks along the normal.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke
from matplotlib.ticker import LogLocator, MaxNLocator, StrMethodFormatter
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.util.arrays import lengths_in_kpc, scalar_in_units
from pynbodyext.plot.image.cmaps import ColorScheme
from pynbodyext.properties import inspect_arepo, iter_arepo_particles


def observe(snapshot, *, center, width=22, resolution=401, bulk=(0, 0, 0), normal=(0, 0, 1), north=None, tiles=None):
    """Read gas generators around the camera and retain the measured maps for reuse."""
    center = lengths_in_kpc(center)
    width = scalar_in_units(width, "kpc", "width")
    if isinstance(bulk, SimArray):
        bulk = bulk.in_units("km s^-1")
    bulk = np.array([scalar_in_units(value, "km s^-1", "bulk") for value in bulk])
    if bulk.shape != (3,):
        raise ValueError("Supply a three-component bulk velocity.")
    camera = viz.Camera((0, 0, 0), normal, width, width, resolution, north=north)
    fields = ("Coordinates", "Density", "Velocities")
    info = inspect_arepo(snapshot, fields=fields)
    radius = 2 * width
    if radius >= info.boxsize_kpc / 2:
        raise ValueError("Choose a camera width smaller than a quarter of the physical box.")
    blocks = iter_arepo_particles(snapshot, fields=fields, center=center, radius=radius, periodic=True)
    sites, densities, velocities = [], [], []
    for block in blocks:
        delta = np.asarray(block["Coordinates"]) - center
        sites.append(delta - info.boxsize_kpc * np.rint(delta / info.boxsize_kpc))
        densities.append(np.asarray(block["Density"]))
        velocities.append(np.asarray(block["Velocities"], dtype=float) - bulk)
    xyz = np.concatenate(sites)
    # Let d be the distance from the center to a retained generator. Every
    # point in the cube is within D/2 of the center, where D is the diagonal.
    # If d + D < radius, that site beats every omitted site and periodic copy.
    nearest = np.linalg.norm(xyz, axis=1).min(initial=np.inf)
    if nearest + np.sqrt(3) * width >= radius:
        raise ValueError("Cannot guarantee Voronoi coverage. Choose a center closer to the gas.")
    rho, velocity = np.concatenate(densities), np.concatenate(velocities)
    if not (np.isfinite(velocity).all() and np.isfinite(rho).all() and (rho > 0).all()):
        raise ValueError("Require finite velocities and positive finite gas density.")
    mesh = viz.VoronoiVolume(
        xyz,
        rho=SimArray(rho, "Msol kpc^-3"),
        vx=SimArray(velocity[:, 0], "km s^-1"),
        vy=SimArray(velocity[:, 1], "km s^-1"),
        vz=SimArray(velocity[:, 2], "km s^-1"),
    )
    request = (
        viz.view(camera)
        .vector("vel", components=("vx", "vy", "vz"))
        .integral("rho", name="Sigma")
        .mean("vel.los", weight="rho", name="velocity")
        .std("vel.los", weight="rho", name="sigma_v")
        .peak_depth("rho", name="depth")
        .mean("vel.horizontal", weight="rho", name="U")
        .mean("vel.vertical", weight="rho", name="V")
    )
    print(f"Tracing {len(xyz):,} gas generators from {len(info.paths)} file(s) at a = {info.a:.6g}.")
    if tiles is not None:
        viz.write_tiles(tiles, mesh, request, tile_shape=(128, 128), batch_size=2048)
        return viz.read_tiles(tiles)
    return request.apply(mesh, batch_size=2048)


def _scale(value):
    """Choose a nearby round number for the length and speed references."""
    decade = 10 ** np.floor(np.log10(value))
    return min(decade * np.array([1, 2, 5, 10]), key=lambda x: abs(x - value))


def draw(
    result: viz.Observation, output: Path, title: str = "AREPO gas kinematics", *, colors: ColorScheme | None = None
) -> None:
    """Display four registered maps and the transverse velocity on the same detector."""
    if colors is None:
        colors = ColorScheme(density="magma", velocity="RdBu_r")
    cam = viz.Camera.from_dict(result.camera)
    width = cam.depth
    images = dict(result.images)
    column = images["Sigma"]
    images["Sigma"] = column.with_data(column.data * column.units.ratio("Msol pc^-2"), units="Msol pc^-2")
    speed = max(1.0, np.max(np.abs(images["velocity"].data)))
    dispersion = max(1.0, np.max(images["sigma_v"].data))
    styles = {
        "Sigma": {"cmap": colors.density, "norm": "log"},
        "velocity": {"cmap": colors.velocity, "vmin": -speed, "vmax": speed},
        "sigma_v": {"cmap": colors.dispersion, "vmin": 0, "vmax": dispersion},
        "depth": {"cmap": colors.depth, "vmin": 0, "vmax": width},
    }
    labels = [
        ("Gas surface density", r"$M_\odot$ pc$^{-2}$"),
        ("Mean line-of-sight velocity", r"km s$^{-1}$"),
        ("Line-of-sight dispersion", r"km s$^{-1}$"),
        ("Depth of peak density", "kpc from near plane"),
    ]
    ink, muted = colors.foreground, colors.muted
    fig = Figure(figsize=(11, 13.5), facecolor=colors.background)
    FigureCanvasAgg(fig)
    fig.text(0.05, 0.952, title, color=ink, size=21, weight="bold")
    fig.text(0.95, 0.955, f"{width:g} kpc cube    ·    {cam.resolution[0]}² pixels", ha="right", color=muted, size=11)
    positions = [(0.05, 0.53), (0.52, 0.53), (0.05, 0.1), (0.52, 0.1)]
    axes = {key: fig.add_axes((x, y, 0.43, 0.35)) for key, (x, y) in zip(styles, positions, strict=True)}
    grid = viz.panels(images, camera=cam, fields=list(styles), axes=axes, styles=styles, colorbar=False)
    for key, (x, y), (label, unit) in zip(styles, positions, labels, strict=True):
        panel = grid[key]
        panel.ax.set_axis_off()
        panel.ax.set_title("")
        panel.ax.set_title(label, loc="left", color=ink, size=13, weight="bold", pad=10)
        panel.ax.set_title(unit, loc="right", color=muted, size=10, pad=10)
        bar = fig.colorbar(panel.artist, cax=fig.add_axes((x, y - 0.016, 0.43, 0.008)), orientation="horizontal")
        if key == "Sigma" and 10 < panel.artist.norm.vmax / panel.artist.norm.vmin < 1000:
            bar.locator = LogLocator(subs=(1, 2, 5))
            bar.formatter = StrMethodFormatter("{x:g}")
            bar.update_ticks()
        elif key != "Sigma":
            bar.locator = MaxNLocator(nbins=6)
            bar.update_ticks()
        bar.ax.tick_params(which="both", colors=muted, labelsize=9)
        bar.outline.set_visible(False)

    plane = grid["Sigma"]
    plane.scalebar(f"{_scale(width / 5):g} kpc", loc="lower left", size_vertical=width / 220, borderpad=1)
    reference = _scale(max(1.0, np.percentile(np.hypot(images["U"].data, images["V"].data), 95)))
    # Leave room for the scale bar and complete arrowheads at the boundaries.
    x, y = np.meshgrid(plane.image.x_centers / width, plane.image.y_centers / width)
    hide = (np.maximum(np.abs(x), np.abs(y)) > 0.45) | ((x < -0.15) & (y < -0.37))
    components = [images[k].with_data(np.where(hide, np.nan, images[k].data)) for k in ("U", "V")]
    arrows = plane.vectors(
        *components, step=max(1, cam.resolution[0] // 16), scale=18 * reference, width=0.0034, pivot="mid", alpha=0.9
    )
    arrows.set_path_effects([withStroke(linewidth=0.8, foreground="#14152c99")])
    plane.ax.quiverkey(
        arrows, 0.066, 0.022, reference, f"{reference:g} km/s", coordinates="figure", labelpos="E", labelcolor=ink
    )
    fig.text(
        0.184,
        0.018,
        "Arrows show transverse flow. Velocities are density weighted. Positive values recede.",
        color=muted,
        size=10,
    )
    fig.savefig(output, dpi=160)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Snapshot file or directory containing all its shards")
    parser.add_argument("--center", type=float, nargs=3, required=True, help="Physical position in kpc")
    parser.add_argument("--width", type=float, default=22, help="Physical cube side in kpc")
    parser.add_argument("--resolution", type=int, default=401, help="Pixels on each side")
    parser.add_argument("--bulk", type=float, nargs=3, default=(0, 0, 0), help="Velocity to subtract in km/s")
    parser.add_argument("--normal", type=float, nargs=3, default=(0, 0, 1), help="Near-to-far direction")
    parser.add_argument("--north", type=float, nargs=3, help="Direction to project upwards")
    parser.add_argument("--output", type=Path, default=Path("arepo-gas.png"))
    parser.add_argument("--tiles", type=Path, help="Write all six scientific maps to a new tiled HDF5 file")
    parser.add_argument("--title", default="AREPO gas kinematics")
    parser.add_argument("--colors", type=ColorScheme.from_json, metavar="FILE", help="JSON map and annotation colours")
    args = parser.parse_args()
    obs = observe(
        args.snapshot,
        center=args.center,
        width=args.width,
        resolution=args.resolution,
        bulk=args.bulk,
        normal=args.normal,
        north=args.north,
        tiles=args.tiles,
    )
    draw(obs, args.output, args.title, colors=args.colors)
    print(args.output)
