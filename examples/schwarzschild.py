"""Infer a rotating population of tilted rings in one fixed spherical field."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from pynbodyext import properties as p, viz
from pynbodyext.analysis import schwarzschild as sc

TOTAL = 1.3e9  # Tracer mass in solar units, independent of the fixed potential.


def ring_grid(field, radii=14):
    """Specify energy, Lz and several node angles, without a particle catalogue."""
    radius, tilt = np.meshgrid(np.linspace(0.35, 3.35, radii), np.array([-1.0, -0.65, -0.3, 0.0, 0.35, 0.7, 1.0]))
    radius, tilt = radius.ravel(), tilt.ravel()
    sites = radius[:, None] * [1.0, 0.0, 0.0]
    phi, force = field.evaluate(sites)
    vc = np.sqrt(-radius * np.asarray(force)[:, 0])
    levels = np.asarray(phi) + 0.5 * vc**2
    age = 9.0 - 5.0 * tilt
    starts = sc.start_space(
        field, sites, levels, lz=tilt * radius * vc, angle=np.pi / 2, azimuths=4, tags={"age": age}, seed=15
    )
    # Rotation increases toward the outside. Negative tilt is counter-rotation.
    cold = np.exp(-(((tilt - 1.0) / 0.28) ** 2))
    mass = radius * np.exp(-radius / 1.1) * (0.15 + np.exp(-radius / 0.8) + cold * radius)
    mass = mass[starts.parent]
    return starts, TOTAL * mass / mass.sum()


def analytic_stars(starts, mass, n_phase=512):
    """Observe uniform circular phases, independently of the integrated trajectories."""
    q0, v0 = np.asarray(starts.position), np.asarray(starts.velocity)
    speed = np.linalg.norm(v0, axis=1)
    omega = (speed / np.linalg.norm(q0, axis=1))[:, None, None]
    angle = 2 * np.pi * (np.arange(n_phase) + 0.5) / n_phase
    co, si = np.cos(angle)[:, None], np.sin(angle)[:, None]
    q = q0[:, None, :] * co + v0[:, None, :] * si / omega
    v = v0[:, None, :] * co - q0[:, None, :] * si * omega
    return q.reshape(-1, 3), v.reshape(-1, 3), np.repeat(mass / n_phase, n_phase)


def observations(view, target):
    # Illustrative errors in Msol, Msol km/s and Msol (km/s)^2. No dispersion is added linearly.
    return [
        view.constraint(key, target, error=scale * TOTAL) for key, scale in (("F", 0.0003), ("Fv", 0.035), ("Fv2", 5.0))
    ]


def convergence(output, lib, view, target, held_out, baseline):
    """Change the baseline, time sampling and launch grid independently."""
    field = p.PotentialModel.load(output / "field.npz")
    camera = viz.Camera.from_dict(view.geometry["camera"])
    face = viz.Camera.from_dict(held_out.geometry["camera"])
    psf = view.geometry["psf"]
    fits = [baseline]

    def trial(label, alternative):
        current = alternative.project(camera, psf=psf, velocity_edges=view.geometry["velocity_edges"])
        result = alternative.fit(
            *observations(current, target),
            total_mass=TOTAL,
            groups="parent",
            tolerance=1.0e-7,
            regularization=16.0 * alternative.n_columns / TOTAL**2,
        )
        other = alternative.project(face, psf=psf).constraint("F", held_out, error=0.0003 * TOTAL)
        result.save(output / f"{label}-fit.h5")
        fits.append(result)
        print(
            f"{label:14}    data {result.chi2:8.2f}    held out {result.score(other):8.2f}    "
            f"unclassified {result.family_fractions.get('unclassified', 0.0):.1%}"
        )
        return current

    # The 768 Myr control produces one longer measurement. Test two time
    # samples and the full quadrature without changing this trajectory.
    t = field.integrate(lib.starts.position, lib.starts.velocity, dt=0.25, steps=3072, stride=2, method="yoshida4")
    longer = trial("long", sc.build_library(t, lib.starts, max_samples=512, seed=16, classify=True))
    varied = trial("other-seed", sc.build_library(t, lib.starts, max_samples=512, seed=17, classify=True))
    full = trial("full-clock", sc.build_library(t, lib.starts, max_samples=None, classify=True))
    for name, other in (("baseline", view), ("seed", varied), ("quadrature", full)):
        delta = longer.compare(other)
        print(f"Median per-orbit variation against {name} {np.nanmedian(delta.variation):.4f}")
        delta.save(output / f"variation-{name}.h5")
    del t, varied, full, longer
    # Keep the same data when the library omits half the launch radii.
    sparse_starts, _ = ring_grid(field, radii=7)
    reduced = sc.build_library(
        field,
        sparse_starts,
        dt=0.25,
        steps=3072,
        stride=2,
        method="yoshida4",
        max_samples=None,
        classify=True,
        batch_size=64,
    )
    trial("seven-radii", reduced)
    sc.compare_fits(*fits).save(output / "convergence.h5")


def run(output: Path, *, check_convergence: bool = False):
    """Fit three raw LOS moments, then test the solution on a second detector."""
    output.mkdir(parents=True)
    field = p.fit_potential([[1.0, 0, 0]], [3.0e10], scale_radius=1.25, basis="plummer", nmax=0, lmax=0)
    field.save(output / "field.npz")
    starts, truth = ring_grid(field)
    lib = sc.build_library(
        field,
        starts,
        dt=0.25,
        # A finite baseline leaves some of the outer rings without a family label.
        steps=1536,
        stride=2,
        method="yoshida4",
        max_samples=512,
        seed=16,
        classify=True,
        batch_size=64,
        path=output / "library.h5",
    )
    assert lib.valid.all()
    print("Launches and frequency candidates", lib.n_columns, lib.family_counts)
    print(f"Maximum invariant drift {lib.max_relative_error.max():.3g}")
    # Re-open without a live field or integration. Each new detector visits the saved phases once.
    del field, lib
    lib = sc.OrbitLibrary.load(output / "library.h5", lazy=True)
    camera = viz.Camera([0, 0, 0], [0.23, 0.86, 0.46], (6.4, 5.6), 8.0, (40, 35), north=[0, 0, 1])
    psf = np.outer([1, 2, 1], [1, 2, 1])
    view = lib.project(camera, psf=psf, velocity_edges=np.linspace(-260.0, 260.0, 27), path=output / "inclined.h5")
    face = lib.project(viz.Camera([0, 0, 0], [0, 0, 1], 7.0, 8.0, (22, 22)), psf=psf, path=output / "face.h5")
    stars = analytic_stars(starts, truth)
    target = view.observe(*stars)
    target.save(output / "target.h5")
    constraints = observations(view, target)
    held_out = face.observe(*stars)
    held_out.save(output / "held-out.h5")
    validate = face.constraint("F", held_out, error=0.0003 * TOTAL)
    strengths = (0.0, 1.0, 16.0, 256.0)
    fits = []
    for index, strength in enumerate(strengths):
        solution = lib.fit(
            *constraints,
            total_mass=TOTAL,
            groups="parent",
            tolerance=1.0e-7,
            regularization=strength * lib.n_columns / TOTAL**2,
        )
        solution.save(output / f"fit-{index}.h5")
        fits.append(solution)
        print(
            f"Penalty scale {strength:6g}    data {solution.chi2:8.2f}    "
            f"held out {solution.score(validate):8.2f}    effective orbits {solution.effective_orbits:6.1f}"
        )
    # Fix a reference for display. Scores are numerical discrepancies for the supplied scales.
    fit = sc.WeightFit.load(output / "fit-2.h5")
    prediction = view.predict(fit)
    prediction.save(output / "prediction.h5")
    prediction.difference(target).save(output / "residuals.h5")
    print("Rank in tied bundle coordinates", fit.diagnostics["rank"], "of", fit.diagnostics["columns"])
    print(f"Outside the detector {prediction.budget['outside'] / TOTAL:.2%}")
    print(f"Additional PSF loss {prediction.budget['psf_loss'] / TOTAL:.2%}")
    print(f"Mass distance to the planted distribution {np.abs(np.asarray(fit.weights) - truth).sum() / TOTAL:.3f}")
    np.testing.assert_allclose(fit.weights.sum(), TOTAL)
    np.testing.assert_allclose(prediction.F.sum() + prediction.budget["outside"] + prediction.budget["psf_loss"], TOTAL)
    np.save(output / "planted-masses.npy", truth, allow_pickle=False)
    comparison = sc.compare_fits(*fits, validation=[validate])
    comparison.save(output / "sensitivity.h5")
    lib.resample(fit, 5000, seed=17).save(output / "draws.h5")
    bins = (np.linspace(0.2, 3.5, 15), np.linspace(-1.15, 1.15, 8))
    histograms = {}
    for i in (0, 2, 3):
        histogram = fits[i].distribution(*bins, coordinate="epsilon")
        histogram.save(output / f"distribution-{i}.h5")
        histograms[f"Scale {strengths[i]:g}"] = histogram
    from matplotlib import pyplot as plt

    def save(fig, name):
        fig.savefig(output / name, dpi=145, bbox_inches="tight")
        plt.close(fig)

    # Hide very faint pixels only in the velocity and dispersion display.
    keep = np.asarray(target.F) > 0.01 * float(target.F.max())
    panels = viz.orbit_panels(target, prediction, kinematic_mask=keep, figsize=(13, 10))
    panels.figure.suptitle("Tilted rings   ·   Kinematics above 1% of peak target flux")
    save(panels.figure, "fit.png")
    save(viz.orbit_family_panels(view, fit, figsize=(12, 4)).figure, "families.png")
    save(viz.orbit_distribution(histograms, marginals=True, figsize=(12, 4)).figure, "distribution.png")
    save(
        viz.orbit_sensitivity(comparison, labels=[f"{v:g}" for v in strengths], xlabel="Penalty scale"),
        "sensitivity.png",
    )
    if check_convergence:
        convergence(output, lib, view, target, held_out, fit)
    return fit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New output directory. Defaults to a temporary location.")
    parser.add_argument("--convergence", action="store_true", help="Vary duration, time sampling and radial coverage.")
    args = parser.parse_args()
    path = args.output or Path(tempfile.mkdtemp()) / "schwarzschild"
    run(path, check_convergence=args.convergence)
    print("Results saved in", path.resolve())
