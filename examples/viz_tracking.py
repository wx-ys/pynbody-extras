"""Compare a fixed view and a galaxy follow shot across three synthetic snapshots.

Run `uv run --no-sync python examples/viz_tracking.py --output tracking.png`.
The disk, its assigned membership and motion illustrate the tracking API.
"""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pynbody
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from pynbody.array import SimArray
from pynbody.halo.number_array import HaloNumberCatalogue

from pynbodyext import Database, viz
from pynbodyext.calculate import Bin1D, Bin3D
from pynbodyext.properties import CenPos, ParticleSample, particle_trajectories


def snapshot(directory, snap, i, center):
    """Write mirrored particle pairs and one central tracer in changing row order."""
    rng = np.random.default_rng(54)
    r = rng.gamma(2, 0.72, 9000)
    r = r[r < 3.7]
    phase = 1.65 * np.log1p(3 * r) + rng.normal(0, 0.18, len(r)) + i * 0.8
    phase[::3] = rng.uniform(0, np.pi, len(phase[::3]))
    arm = np.column_stack((r * np.cos(phase), 0.64 * r * np.sin(phase), rng.normal(0, 0.12, len(r))))
    xyz = np.vstack((np.zeros(3), arm, -arm)) + center
    rows = np.random.default_rng(snap).permutation(len(xyz))
    sim = pynbody.new(dm=len(rows))
    sim["iord"] = 42 + rows
    sim["pos"] = SimArray(xyz[rows], "kpc")
    sim["vel"] = SimArray(np.zeros_like(xyz), "km s^-1")
    sim["mass"] = SimArray(np.full(len(rows), 1e5), "Msol")
    sim["eps"] = np.full(len(rows), 0.04)
    sim["phi"] = np.zeros(len(rows))
    sim.properties["time"] = (0, 0.00012, 0.00028)[i]  # Tipsy code time
    path = directory / f"snapshot_{snap:03d}"
    sim.write(fmt=pynbody.snapshot.tipsy.TipsySnap, filename=str(path))
    disk = pynbody.load(str(path))
    disk.physical_units()
    return disk


def measure(db, directory):
    """Measure the branch and compare the three ways to locate the disk."""
    (directory / "units.param").write_text("dKpcUnit = 1\ndMsolUnit = 1\nbComove = 0\n", encoding="utf-8")
    centers = {(96, 7): (-5, -1.6, 0), (97, 8): (0, 1.6, 0), (99, 7): (5, -1, 0)}
    catalogs, times = {}, {}
    for i, ((snap, number), center) in enumerate(centers.items()):
        disk = snapshot(directory, snap, i, center)
        times[snap] = disk.properties["time"]
        disk["grp"] = np.zeros(len(disk), dtype=int)
        source = db.register(disk, simulation="example", snapshot=str(snap))
        groups = HaloNumberCatalogue(disk, array="grp")
        cat = db.register_catalogue(source, groups, name="groups", revision="1")
        cat.halos[0].subhalos.register(number, particles=disk[:])
        catalogs[snap] = cat
    columns = {
        "SubhaloID": [100, 101, 102],
        "SnapNum": [99, 97, 96],
        "SubfindID": [7, 8, 7],
        "DescendantID": [-1, 100, 101],
        "FirstProgenitorID": [101, 102, -1],
    }
    tree = db.import_sublink(columns, name="disk", revision="1", root=(99, 7), catalogues=catalogs)
    grid = Bin3D(Bin1D("x", -10, 10, 240), Bin1D("y", -6, 6, 144), Bin1D("z", -1, 1, 8))
    cic = grid.queries.deposit("mass", method="cic")
    density = viz.grid(grid, key=cic.density).smooth("100 pc")
    study = tree.study(calculations={"center": CenPos(mode="com"), "tracer": ParticleSample([42]), "density": density})
    table = study.run()
    track = viz.GalaxyTrack.from_study(table, times=times, volume="density")
    branch = viz.GalaxyTrack.from_sublink(tree, (99, 7), times=times, centers=centers)
    particles = particle_trajectories(table, "tracer")
    tracer = viz.GalaxyTrack.from_particles(particles, 42, times=times)
    np.testing.assert_allclose(track.centers, branch.centers, atol=1e-4)
    np.testing.assert_allclose(track.centers, tracer.centers, atol=1e-4)
    return track


def run(output):
    """Read each pinned volume once and use the same color scale for every view."""
    fixed = viz.Camera((0, 0, 0), (0, 0, 1), (20, 12), 2, (400, 240))
    zoom = viz.Camera((0, 0, 0), (0, 0, 1), (9, 5.4), 2, (400, 240))
    ink, muted, accent = "#f4f5fc", "#c1c6d7", "#70e3d5"
    fig = Figure(figsize=(12, 7.3), facecolor="#11131f")
    FigureCanvasAgg(fig)
    fig.text(0.04, 0.921, "Following a synthetic disk", color=ink, size=21, weight="bold")
    fig.text(0.96, 0.926, "SubLink main branch", ha="right", color=accent, size=12)
    fig.text(0.04, 0.853, "Fixed camera    /    20 × 12 kpc", color=ink, size=12)
    fig.text(0.04, 0.451, "Tracking the center of mass    /    9 × 5.4 kpc", color=ink, size=12)
    with TemporaryDirectory() as folder, Database(Path(folder) / "tracking.sqlite") as db:
        track = measure(db, Path(folder))
        for i, (sample, scene) in enumerate(track.timeline(zoom, db=db).snapshots()):
            for row, (cam, width) in enumerate(((fixed, 20), (sample.camera, 9))):
                column = scene.project(cam)
                density = column.data * column.units.ratio("Msol pc^-2")
                ax = fig.add_axes((0.04 + i * 0.31, 0.516 - 0.398 * row, 0.30, 0.30))
                extent = [-width / 2, width / 2, -width * 0.3, width * 0.3]
                ax.set(xticks=[], yticks=[], facecolor="#000004")
                ax.spines[:].set_color("#282f42")
                image = ax.imshow(density, extent=extent, origin="lower", cmap="magma", norm=LogNorm(0.5, 1600))
                if row == 0:
                    time = float(sample.time.in_units("Myr"))
                    ax.set_title(
                        f"Snapshot {track.snapshots[i]}    ·    {time:.0f} Myr", color=muted, size=10, loc="left"
                    )
                    x, y, _ = sample.camera.center
                    ax.add_patch(Rectangle((x - 4.5, y - 2.7), 9, 5.4, edgecolor=accent, fill=False, lw=1))
    fig.text(0.04, 0.05, r"Projected mass density  [$M_\odot$ pc$^{-2}$]", color=muted, size=11)
    bar = fig.colorbar(image, cax=fig.add_axes((0.40, 0.072, 0.56, 0.014)), orientation="horizontal")
    bar.ax.tick_params(colors=muted, labelsize=9)
    bar.outline.set_visible(False)
    fig.savefig(output, dpi=144)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("tracking.png"))
    run(parser.parse_args().output)
