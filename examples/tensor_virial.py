"""Reproduce a rotating bar, a shared stellar/halo solve and a fixed-volume gas budget."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Pipeline
from pynbodyext.kernels.gas import GAUSS
from pynbodyext.kernels.orbit_units import KPC_PER_MYR
from pynbodyext.kernels.virial import ENERGY, PRESSURE
from pynbodyext.properties import (
    GravitationalTorque,
    VirialFromTorque,
    eulerian_history,
    eulerian_virial,
    tensor_virial,
    triangular_surface,
    virial_history,
    virial_surface,
)

OMEGA = 40.0  # km/s/kpc
TIME_UNIT = 1000 * KPC_PER_MYR  # kpc per km/s per Gyr


def bar(phase, rotating=False):
    """Four tracers in an imposed planar harmonic field. The figure repeats after pi radians."""
    x = np.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    c, s = np.cos(phase), np.sin(phase)
    x = x @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    spin = [0.0, 0.0, OMEGA]
    v = np.cross(spin, x)
    return tensor_virial(
        x,
        v,
        np.full(4, 1e8),
        -(OMEGA**2) * x,
        ids=[1, 2, 3, 4],
        frame="rotating" if rotating else "com",
        omega=spin if rotating else None,
    )


def cycle(n):
    """Compare position curvature and physical velocities over a complete figure cycle."""
    phases = np.linspace(0.0, np.pi, n + 1)
    rows = {i: bar(t) for i, t in enumerate(phases)}
    series = virial_history(rows, dict(enumerate(phases / (OMEGA * TIME_UNIT))))
    # Two axes have opposite curvature. The trace stays constant.
    reference = 6.0e8 * OMEGA**2
    np.testing.assert_allclose(np.trace(series.rhs, axis1=1, axis2=2), 0.0, atol=1.0e-13 * reference)
    np.testing.assert_allclose(series.rhs[:, 0, 0], -reference * np.cos(2 * phases), atol=1.0e-13 * reference)
    np.testing.assert_allclose(bar(0.3, rotating=True).residual, 0, atol=1.0e-13 * reference)
    return series


def components():
    """Measure both receivers with a single pair of source solves in common axes."""
    rng = np.random.default_rng(612)
    sim = pynbody.new(star=96, dm=192, order="star,dm")
    half = np.vstack([rng.normal(size=(48, 3)) * [2.0, 0.85, 0.3], rng.normal(size=(96, 3)) * 4.0])
    x = np.repeat(half, 2, axis=0)
    x[1::2] *= -1
    v = np.repeat(rng.normal(size=half.shape) * [44.0, 38.0, 25.0], 2, axis=0)
    v[1::2] *= -1
    v[:96] += np.cross([0.0, 0.0, 22.0], x[:96])
    sim["pos"] = SimArray(x, "kpc")
    sim["vel"] = SimArray(v, "km s^-1")
    sim["mass"] = SimArray(np.repeat([2.0e7, 1.0e8], [96, 192]), "Msol")
    sim["iord"] = np.arange(len(sim))
    source = GravitationalTorque(("star", "dm"), id_field="iord", method="direct", softening=0.15, threads=1)
    results = Pipeline(
        {
            name: VirialFromTorque(source=source, ids=ids, frame="inertial")
            for name, ids in (("star", sim.star["iord"]), ("dm", sim.dm["iord"]), ("all", None))
        }
    )(sim)
    for key in ("I", "I_dot", "K", "W", "residual"):
        np.testing.assert_allclose(results["star"][key] + results["dm"][key], results["all"][key], rtol=1e-11)
    stars = results["star"]
    axes = stars.principal.I.directions[:, ::-1]
    terms = np.stack([2 * np.asarray(stars.K), *np.asarray(stars.W)])
    projected = np.diagonal(axes.T @ terms @ axes, axis1=1, axis2=2)
    return results, projected


def stream():
    """A uniform, accelerating through-flow with fixed density and stress."""
    xyz = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
    mesh = triangular_surface(xyz, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    # One kpc^3 and two solar masses. Each face receives the same field.
    a = np.array([5.0, 1.0, -2.0])
    field = SimArray([1.0e-10, 2.0e-10, -2.0e-10], GAUSS)
    times = np.array([-0.3, -0.12, 0.0, 0.09, 0.21])
    rows = {}
    for i, t in enumerate(times):
        v = np.array([2.0, -1.0, 1.0]) + t * a
        # A single cell at the centroid suffices for constant stresses and
        # first spatial moments. Its point second moment is constant in time.
        base = tensor_virial([xyz.mean(axis=0)], [v], [2.0], [a], frame="inertial")
        boundary = virial_surface(
            mesh,
            SimArray(v, "km s^-1"),
            SimArray(2.0, "Msol kpc^-3"),
            pressure=SimArray(3.0, PRESSURE),
            magnetic_field=field,
        )
        rows[i] = eulerian_virial(
            base,
            volume=SimArray([1.0], "kpc^3"),
            pressure=SimArray([3.0], PRESSURE),
            magnetic_field=field[None, :],
            boundary=boundary,
            no_feedback=True,
            mass_conserved=True,
            gravity_only=True,
        )
    result = eulerian_history(rows, dict(enumerate((times - times.min()) / TIME_UNIT)))
    assert result.valid[2] and not result.valid[0]
    np.testing.assert_allclose(result.residual[2], 0, atol=3e-13)
    return result


def figure(output, series, counts, errors, projected, scale, gas):
    """Show the analytic control, independent convergence and two signed budgets."""
    from matplotlib.figure import Figure

    ink, blue, teal, orange = "#193449", "#2565AD", "#097E74", "#C95820"
    fig = Figure(figsize=(12.4, 8.4), layout="constrained", facecolor="white")
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.22, hspace=0.05, wspace=0.03)
    (first, second), (third, fourth) = fig.subplots(2, 2)
    titles = (
        "A   Rotating bar in fixed axes",
        "B   Sampling a full figure cycle",
        "C   Forces on the stellar component",
        "D   Gas crossing a fixed volume",
    )
    for ax, title in zip(fig.axes, titles, strict=True):
        ax.set_title(title, loc="left", color=ink, fontsize=14, fontweight="bold", pad=13)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=ink, pad=6)
        ax.grid(axis="y" if ax in (first, second) else "x", color="#E2E9EE")
    t = np.asarray(series.times) * 1000
    fine = np.linspace(0, t[-1], 300)
    amplitude = abs(float(series.rhs[0, 0, 0]))
    first.plot(fine, -np.cos(2 * np.pi * fine / t[-1]), color=blue, lw=2.3, label=r"$(2K+W)_{xx}$")
    first.scatter(
        t,
        np.asarray(series.I_ddot[:, 0, 0]) / (2 * amplitude),
        s=30,
        edgecolor=orange,
        facecolor="white",
        lw=1.6,
        zorder=3,
        label=r"$\ddot I_{xx}/2$",
    )
    first.axhline(0.0, ls="--", color=teal, lw=1.7, label=r"$\mathrm{tr}(2K+W)$")
    first.set(xlabel="Time [Myr]", ylabel="Term / peak xx amplitude", ylim=(-1.2, 1.2))
    first.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncols=3, frameon=False, handlelength=1.8)
    for color, label, values in zip((orange, blue), ("Three points", "Five points"), errors, strict=True):
        second.loglog(counts, values, "o-", ms=5, lw=2, color=color, label=label)
    second.set_xticks(counts, labels=counts)
    second.minorticks_off()
    second.set(xlabel="Intervals per cycle", ylabel="Maximum relative tensor error")
    second.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncols=2, frameon=False)
    y = np.arange(3)
    for i, (color, label, values) in enumerate(
        zip((blue, orange, teal), (r"$2K$", "Stellar gravity", "Halo gravity"), projected, strict=True)
    ):
        third.barh(y + (i - 1) * 0.24, values / scale, height=0.21, color=color, label=label)
    third.set_yticks(y, ["Long axis", "Intermediate", "Short axis"])
    third.invert_yaxis()
    third.set_xlabel("Signed projection / sum of tensor norms")
    third.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncols=3, frameon=False, handlelength=1.2)
    keys = (
        "kinetic",
        "advection",
        "pressure_volume",
        "pressure_surface",
        "magnetic_volume",
        "magnetic_surface",
        "gravity",
        "flux_term",
    )
    labels = (
        "Bulk motion",
        "Advection",
        "Thermal volume",
        "Thermal surface",
        "Magnetic volume",
        "Magnetic surface",
        "Body force",
        r"$-\dot\Phi/2$",
    )
    levels = np.array([0, 1, 2.6, 3.6, 5.2, 6.2, 7.8, 8.8])
    values = np.array([float(gas.terms[key][2, 0, 0]) for key in keys])
    fourth.barh(levels, values, height=0.85, color=[blue if a > 0 else orange for a in values])
    fourth.set_yticks(levels, labels)
    fourth.invert_yaxis()
    fourth.set_xlabel(r"Signed xx term [$\mathrm{M}_{\odot}\,(\mathrm{km/s})^2$]")
    for ax in (third, fourth):
        ax.axvline(0.0, color=ink, lw=0.8)
    fig.savefig(output / "tensor_virial.png", dpi=160)


def run(output: Path):
    """Write reproducible products to a new directory, preserving earlier runs."""
    output.mkdir(parents=True, exist_ok=False)
    series = cycle(20)
    counts = np.array([6, 8, 12, 16, 24, 32, 48, 64])
    errors = np.empty((2, len(counts)))
    for j, n in enumerate(counts):
        results = cycle(int(n))
        for i, k in enumerate((3, 5)):
            errors[i, j] = np.max(results.relative_residual[results.stencil_size == k])
    assert np.all(np.diff(errors, axis=1) < 0)
    results, projected = components()
    gas = stream()
    scale = float(results["star"].scale)
    np.savez(
        output / "tensor_virial.npz",
        time_gyr=series.times,
        I=series.I,
        I_dot=series.I_dot,
        I_ddot=series.I_ddot,
        rhs=series.rhs,
        valid=series.valid,
        intervals=counts,
        stencil_sizes=[3, 5],
        relative_error=errors,
        sources=results["all"].sources,
        star_W=results["star"].W,
        dm_W=results["dm"].W,
        total_W=results["all"].W,
        star_projection=projected,
        star_scale=scale,
        gas_terms=list(gas.terms),
        gas_tensors=np.stack([np.asarray(x)[2] for x in gas.terms.values()]),
        energy_unit=ENERGY,
        inertia_unit=str(series.I.units),
        rate_unit=str(series.I_dot.units),
    )
    figure(output, series, counts, errors, projected, scale, gas)
    print(f"Bar comparison at 64 intervals  {errors[0, -1]:.3g} (three), {errors[1, -1]:.3g} (five)")
    print(f"Gas comparison at the centre epoch  {gas.relative_residual[2]:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for the PNG and NPZ products.")
    args = parser.parse_args()
    if args.output is not None:
        run(args.output)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp) / "sample")
