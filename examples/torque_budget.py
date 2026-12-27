"""Check torque signs on a disc and time integration on a softened circular binary."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pynbody
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import Pipeline
from pynbodyext.properties import GravitationalTorque, TorqueMap, TorqueMatrix, TorqueProfile, angular_momentum_budget

MASS = 1e9  # Msol per body
RADIUS = 1.0  # kpc
OFFSET = 0.5  # kpc from the measurement origin to the centre of mass
EPS = 0.2  # kpc
G = units.G.in_units("kpc km^2 s^-2 Msol^-1")
OMEGA = np.sqrt(2 * G * MASS / ((2 * RADIUS) ** 2 + EPS**2) ** 1.5)


def binary(phase: float) -> SimSnap:
    """Equal masses on opposite sides of a circle, observed about a displaced origin."""
    sim = pynbody.new(star=1, dm=1, order="star,dm")
    e = np.array([np.cos(phase), np.sin(phase), 0.0])
    tangent = np.cross([0, 0, 1], e)
    offsets = np.array([RADIUS, -RADIUS])[:, None]
    sim["pos"] = SimArray(offsets * e + [OFFSET, 0, 0], "kpc")
    sim["vel"] = SimArray(OMEGA * offsets * tangent, "km s^-1")
    sim["mass"] = SimArray(np.full(2, MASS), "Msol")
    sim["iord"] = np.array([101, 202], dtype=np.int64)
    return sim


def binary_budget(intervals: int):
    """Compare endpoint trapezoids to the analytic integral through a quarter orbit."""
    phases = np.linspace(0.0, np.pi / 2, intervals + 1)
    times = SimArray(phases / OMEGA, "kpc s km^-1")
    force = GravitationalTorque("dm", target="star", method="direct", softening=EPS, id_field="iord", threads=1)
    frames = [force(binary(phase)) for phase in phases]
    exchange = TorqueMatrix(["star", "dm"], method="direct", softening=EPS, threads=1)(binary(phases[-1]))
    sampled = angular_momentum_budget(frames, times)
    # Integrate -m C R omega^2 sin(phase) analytically. No measured change is used.
    exact = SimArray(np.zeros((intervals, 3)), "Msol kpc km s^-1")
    exact[:, 2] = MASS * OFFSET * RADIUS * OMEGA * np.diff(np.cos(phases))
    integrated = angular_momentum_budget(frames, times, impulses={"gravity": exact})
    return sampled, integrated, exchange


def disc_measurements():
    """Resolve a two-lobed stellar field and a central mass on a gas layer."""
    edges = np.linspace(-4, 4, 161)
    mid = (edges[:-1] + edges[1:]) / 2
    x, y = (v.ravel() for v in np.meshgrid(mid, mid))
    r = np.hypot(x, y)
    # Rotate the gas density pattern in the plane relative to the stellar pair.
    azimuth = np.arctan2(y, x) - np.deg2rad(25)
    density = 1e7 * np.exp(-r / 1.7) * (1 + 0.5 * np.cos(2 * azimuth))
    sim = pynbody.new(star=2, dm=1, gas=len(r), order="star,dm,gas")
    gas = np.column_stack((x, y, np.zeros_like(r)))
    sim["pos"] = SimArray(np.vstack(([[1.25, 0, 0], [-1.25, 0, 0], [0, 0, 0]], gas)), "kpc")
    sim["mass"] = SimArray(np.r_[2e9, 2e9, 1e10, density * np.diff(edges)[0] ** 2], "Msol")
    field = GravitationalTorque(
        ["star", "dm"], target="gas", softening={"star": 0.4, "dm": 0.6, "gas": 0.1}, method="direct", threads=1
    )
    # A shared source in one graph avoids solving gravity for each plot.
    return Pipeline(
        {"sky": TorqueMap(edges, edges, source=field), "rings": TorqueProfile(np.linspace(0, 6, 31), source=field)}
    )(sim)


def _figure(output: Path, sky, rings, counts: np.ndarray, errors: np.ndarray) -> None:
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.figure import Figure

    from pynbodyext.imaging.image import ImageData

    fig = Figure(figsize=(11.2, 5.9), facecolor="white")
    grid = fig.add_gridspec(
        2, 2, width_ratios=[1.05, 1], left=0.065, bottom=0.17, top=0.83, right=0.967, wspace=0.27, hspace=0.78
    )
    ax = fig.add_subplot(grid[:, 0])
    profile = fig.add_subplot(grid[0, 1])
    cadence = fig.add_subplot(grid[1, 1])
    navy, teal, red = "#142f47", "#006e78", "#b03929"
    fig.text(0.062, 0.929, "Gravitational torque and angular momentum", weight="bold", size=18, color=navy)
    fig.text(0.063, 0.88, "Gas density contours and stellar sources", size=11, color=navy)
    image = ImageData(sky.specific_projected[0], x_edges=sky.x_edges, y_edges=sky.y_edges)
    values = np.asarray(image.data) / 1e3
    limit = np.max(np.abs(values))
    artist = ax.pcolormesh(image.x_edges, image.y_edges, values, cmap="RdBu_r", norm=TwoSlopeNorm(0, -limit, limit))
    mass = np.asarray(sky.mass)
    ax.contour(
        image.x_centers,
        image.y_centers,
        mass / mass.max(),
        levels=[0.12, 0.3, 0.54],
        colors=navy,
        linewidths=0.75,
        alpha=0.55,
    )
    ax.scatter([-1.25, 1.25], [0, 0], c=navy, s=35, edgecolors="white", linewidths=0.8, marker="D")
    ax.set(aspect="equal", xlabel="x  [kpc]", ylabel="y  [kpc]", xticks=[-4, -2, 0, 2, 4], yticks=[-4, -2, 0, 2, 4])
    bar = fig.colorbar(artist, cax=fig.add_axes([0.098, 0.063, 0.33, 0.019]), orientation="horizontal")
    bar.ax.tick_params(labelsize=8, length=2, pad=2)
    bar.set_label(r"Specific stellar torque  $\tau_z/m$  [$10^3$ (km/s)$^2$]", size=9, labelpad=0)
    profile.set_title("Total stellar torque on gas per annulus", loc="left", size=11, color=navy, weight="bold")
    edges = np.asarray(rings.edges)
    radius = (edges[:-1] + edges[1:]) / 2
    profile.axhline(0, color=navy, lw=1, ls="--")
    profile.plot(radius, np.asarray(rings.projected[0]) / 1e10, color=red, lw=2)
    profile.set(xlabel="Cylindrical radius  [kpc]", ylabel=r"$\tau_z$  [$10^{10}$ M$_\odot$ (km/s)$^2$]", xlim=(0, 5.8))
    cadence.set_title("Quarter-orbit sampling error in a binary", loc="left", size=11, color=navy, weight="bold")
    cadence.loglog(counts, 100 * errors, color=teal, lw=2, marker="o", markersize=5)
    cadence.set_xticks(counts, labels=counts.astype(str))
    cadence.set(xlabel="Number of equal time intervals", ylabel=r"Error in $\Delta L_z$  [%]")
    cadence.grid(axis="y", alpha=0.22)
    for panel in (ax, profile, cadence):
        panel.tick_params(colors=navy, labelsize=9, length=3)
        panel.xaxis.label.set_color(navy)
        panel.yaxis.label.set_color(navy)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
    fig.savefig(output / "torque_budget.png", dpi=170)


def run(output: Path) -> None:
    """Write physical measurements and a diagnostic figure in a new directory."""
    output.mkdir(parents=True)
    data = disc_measurements()
    sky, rings = data["sky"], data["rings"]
    counts = np.array([1, 2, 4, 8, 16, 32])
    errors = np.empty(len(counts))
    for i, count in enumerate(counts):
        sampled, known, exchange = binary_budget(int(count))
        total = sampled.cumulative()
        change = float(total.delta[-1, 2])
        errors[i] = abs(float(total.residual[-1, 2]) / change)
        assert np.max(np.abs(known.residual)) < 1e-13 * abs(change)
        assert exchange.conservation_expected
    print(f"Quarter-orbit error at one and eight intervals  {errors[0]:.3%} and {errors[3]:.3%}")
    print(f"Signed stellar torque  {float(rings.projected[0].sum()):.6g} Msol (km/s)^2")
    np.savez(
        output / "torques.npz",
        projected=sky.projected,
        specific_projected=sky.specific_projected,
        gas_mass=sky.mass,
        mass_unit="Msol",
        x_edges=sky.x_edges,
        y_edges=sky.y_edges,
        ring_torque=rings.projected,
        edges=rings.edges,
        sources=sky.sources,
        intervals=counts,
        errors=errors,
        length_unit="kpc",
        torque_unit="Msol km^2 s^-2",
        specific_unit="km^2 s^-2",
    )
    _figure(output, sky, rings, counts, errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for measurements and the figure")
    args = parser.parse_args()
    destination = args.output or Path(tempfile.mkdtemp()) / "example"
    run(destination)
    print(destination)
