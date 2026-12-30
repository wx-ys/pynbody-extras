"""Validate selection, weak perturbations and noise against analytic controls.

Run with python -m benchmarks.compare.adaptive_accuracy. Use one BLAS thread.
The experiment records errors for individual realizations before aggregation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import roots_jacobi, roots_legendre

from benchmarks.compare.potential_controls import (
    DISK,
    MASS,
    composite_field,
    composite_sources,
    dehnen_field,
    disk_field,
    disk_sources,
    injected,
    rings,
    sectoral,
    sphere,
    spherical_field,
)
from pynbodyext.kernels import _scf
from pynbodyext.kernels.field_diagnostics import residuals
from pynbodyext.kernels.force_reference import particle_reference
from pynbodyext.kernels.orbit_units import GRAVITY, KPC_PER_MYR
from pynbodyext.properties import direct_field, fit_adaptive_potential, fit_potential, integrate_orbit


def _error(points, measured, reference):
    result = residuals(points, *map(np.asarray, measured[:2]), *reference[:2], 0.0)
    return {
        k: result[k]["p95"]
        for k in (
            "force",
            "potential",
            "absolute",
            "direction",
            "tangential",
            "vertical",
            "m1",
            "m2",
            "m1_phase",
            "m2_phase",
        )
    }


def spheres(counts, draws):
    """Distinguish sampling and softening effects from field approximation error."""
    records = []
    for basis, scale, mass in (("hernquist", 0.43, 3 * MASS), ("plummer", 2.1, 0.6 * MASS)):

        def exact(q, basis=basis, scale=scale, mass=mass):
            return spherical_field(q, basis, scale, mass)

        selection = {k: v * scale for k, v in rings().items()}
        validation = {k: v * scale for k, v in rings(0.37, nphi=9).items()}
        validation["extreme"] = scale * np.array([[0.0, 0.0, 0.001], [0.0, 0.0, 1.0], [60.0, 0.0, 0.0]])
        q = np.concatenate(list(validation.values()))
        truth = exact(q)
        for n in counts:
            for seed in range(draws):
                x, m = sphere(n, basis, scale, mass, seed=91 + seed)
                best = fit_adaptive_potential(
                    x,
                    m,
                    targets=selection,
                    validation=validation,
                    goal="smooth",
                    reference=exact,
                    candidates="scf",
                    protect=(),
                )
                fixed = fit_potential(x, m, basis=basis, scale_radius=scale, nmax=8, lmax=4)
                record = {
                    "basis": basis,
                    "n": n,
                    "seed": 91 + seed,
                    "adaptive": _error(q, best.evaluate(q), truth),
                    "fixed": _error(q, fixed.evaluate(q), truth),
                    "passed": best.quality["passed"],
                    "regions": {k: v["force"]["p95"] for k, v in best.quality["validation"]["regions"].items()},
                    "settings": best.quality["source"]["all"]["settings"],
                    "particle": [],
                }
                for ratio in (0.03, 0.2):
                    eps = scale * ratio
                    oracle = particle_reference(x, m, eps, "plummer", q[:8], derivatives=False)
                    direct = tuple(map(np.asarray, direct_field(x, m, softening=eps, threads=1)(q)))
                    record["particle"].append(
                        {
                            "eps_over_scale": ratio,
                            "oracle": _error(q[:8], tuple(a[:8] for a in direct), oracle),
                            "direct_vs_smooth": _error(q, direct, truth),
                            "smooth_fit_vs_direct": _error(q, best.evaluate(q), direct),
                        }
                    )
                records.append(record)
    return records


def _inner_orders(gamma, scale, inner):
    """Separate radial truncation from source quadrature in the unsampled centre."""
    ref = dehnen_field(inner, gamma)
    result = {}
    for method, nodes in (("legendre", 96), ("legendre", 384), ("jacobi", 96), ("jacobi", 192)):
        if method == "jacobi":
            t, w = roots_jacobi(nodes, 0, 2 - gamma)
        else:
            t, w = roots_legendre(nodes)
            w *= ((1 + t) / 2) ** (2 - gamma)
        # For lmax=0 only the radius of each shell enters the projection.
        shells = np.zeros((nodes, 3))
        shells[:, 0] = (1 + t) / (1 - t)
        fit = fit_potential(shells, w * (MASS / w.sum()), scale_radius=scale, basis="hernquist", nmax=64, lmax=0)
        result[f"{method}_{nodes}"] = _error(inner, fit.evaluate(inner), ref)["force"]
    return result


def varying_slope(gamma):
    """Compare tight term budgets for a spherical density outside the two matched families."""
    x, mass = sphere(96, "hernquist", quadrature=True)
    r = np.linalg.norm(x, axis=1)
    # Reweight dM proportional to u du into u^(2-gamma) du at fixed total mass.
    mass *= (r / (1 + r)) ** (1 - gamma)
    mass *= MASS / mass.sum()

    def reference(q):
        return dehnen_field(q, gamma)

    def targets(radius, phase):
        index = np.arange(len(radius))
        polar = phase + index * 1.72
        azimuth = phase + index * 0.314
        return radius[:, None] * np.column_stack(
            (np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar))
        )

    radii = np.geomspace(0.08, 25, 60)
    sample = targets(radii, 0.173)
    check = targets(radii * 1.017, 0.9)
    inner = targets(np.geomspace(0.001, 0.04, 24), 0.37)
    result = {"gamma": gamma}
    for budget in (1, 9):
        fit = fit_adaptive_potential(
            x,
            mass,
            targets=sample,
            validation=check,
            goal="smooth",
            reference=reference,
            candidates="scf",
            limits={"force": 0.05},
            max_terms=budget,
        )
        q = fit.quality
        errors = q["validation"]["regions"]["targets"]
        result[f"terms_{budget}"] = {
            "passed": q["passed"],
            "settings": q["source"]["all"]["settings"],
            "force": errors["force"]["p95"],
            "density": errors["density"]["p95"],
            "mass": q["validation"]["mass_error"],
            "inner_force": _error(inner, fit.evaluate(inner), reference(inner))["force"],
        }
    result["inner_n64"] = _inner_orders(gamma, result["terms_9"]["settings"]["scale_radius"], inner)
    return result


def covariance(n=1024, draws=128):
    """Compare the actual variance between realizations with both estimates."""
    realized, influence, poisson = [], [], []
    for seed in range(draws):
        x, m = sphere(n, "plummer", seed=810 + seed)
        args = (x, m, 1.0, 1, 2, "plummer")
        stats = _scf.project_statistics(*args)
        realized.append(stats["raw"])
        influence.append(stats["variance"])
        if seed < 16:
            poisson.append(_scf.project_statistics(*args, bootstrap=96, seed=910 + seed)["variance"])
    actual = np.var(realized, axis=0, ddof=1)
    return {
        "n": n,
        "realizations": draws,
        "bootstrap": 96,
        "variance": actual.tolist(),
        "influence_over_observed": (np.mean(influence, axis=0) / actual).tolist(),
        "bootstrap_over_observed": (np.mean(poisson, axis=0) / actual).tolist(),
    }


def denoising(n, seed, *, bar):
    """Use identical observations and fixed bases for raw and protected filters."""
    q = rings(0.23, 32)["bar"]
    if bar:
        modes = {"b1": 0.04, "b2": 0.08}
        x, m = injected(n, quadrature=False, seed=seed, **modes)
        truth = sectoral(q, **modes)
    else:
        x, m = sphere(n, "plummer", seed=seed)
        truth = spherical_field(q, "plummer")
    raw = _scf.project_statistics(x, m, 1.0, 8, 6, "plummer")
    record = {"n": n, "seed": seed, "bar": bar}
    for name, strength, protected in (
        ("raw", 0.0, ()),
        ("filtered", 3.0, ()),
        ("protected", 3.0, ((0, 1, 1), (0, 2, 2))),
    ):
        c, _ = _scf.truncate(raw, 8, 6, "none", strength, protected)
        f = _scf.scf_field(c, 1.0, GRAVITY, "numpy", "plummer")
        record[name] = _error(q, f(q), truth)
    return record


def weak_modes():
    """Integrate a known, positive perturbation with high-order quadrature."""
    x, m = injected()
    candidates = [
        {"basis": "plummer", "scale_radius": 1.0, "nmax": n, "lmax": l, "symmetry": s, "shrinkage": w}
        for n, l, s, w in (
            (0, 0, "none", 0.0),
            (0, 2, "axisymmetric", 0.0),
            (0, 2, "triaxial", 0.0),
            (0, 2, "none", 4.0),
            (0, 2, "none", 0.0),
            (4, 4, "none", 1.0),
        )
    ]
    # Include a weak bar in every group and an off-axis, near-polar check.
    limits = {"force": 0.05, "tangential": 0.05, "m1": 0.05, "m2": 0.05, "m1_phase": 1.0, "m2_phase": 1.0}
    return fit_adaptive_potential(
        x,
        m,
        goal="smooth",
        reference=sectoral,
        targets=rings(),
        validation=rings(0.34),
        candidates=candidates,
        limits=limits,
        protect=((0, 1, 1), (0, 2, 2)),
    )


def galaxy(nr=128, nphi=192):
    """Fit a three-component galaxy. Confirm the finite sheet converges separately."""
    x, m, components = composite_sources(nr, nphi)
    return fit_adaptive_potential(
        x,
        m,
        targets=rings(),
        validation=rings(0.34),
        components=components,
        goal="smooth",
        reference=composite_field,
        limits={"vertical": 0.03, "force": 0.01},
    )


def _selected(model):
    q = model.quality
    return {
        "selected": q["selected"],
        "passed": q["passed"],
        "search": q["search"],
        "scores": [c["score"] for c in q["candidates"]],
        "validation": {
            k: {
                m: v[m]["p95"]
                for m in ("force", "potential", "density", "vertical", "tangential", "m1", "m2", "m1_phase", "m2_phase")
            }
            for k, v in q["validation"]["regions"].items()
        },
    }


def orbit_errors():
    """Compare exact phase, discrete dispersion and measured frequency in physical units."""
    results = []
    for omega in (1.0, 1.01):

        def field(points, omega=omega):
            return 0.5 * omega**2 * np.sum(points**2, axis=-1), -(omega**2) * points

        for cycles in (5, 20, 50):
            for method, samples in (("leapfrog", 32), ("leapfrog", 64), ("dop853", 32)):
                dt = 2 * np.pi / samples
                track = integrate_orbit(
                    field,
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    dt=dt / KPC_PER_MYR,
                    steps=cycles * samples,
                    method=method,
                    **({"rtol": 1e-11, "atol": 1e-13} if method == "dop853" else {}),
                )
                x = np.asarray(track.position[:, 0, 0])
                v = np.asarray(track.velocity[:, 0, 0]) / omega
                phase = float(np.unwrap(np.angle(x - 1j * v))[-1])
                measured = float(track.frequency_map(min_cycles=1.0).omega[0, 0])
                expected = omega if method == "dop853" else 2 * np.arcsin(0.5 * omega * dt) / dt
                results.append(
                    {
                        "omega": omega,
                        "cycles": cycles,
                        "samples": samples,
                        "method": method,
                        "energy_error": float(np.max(np.abs(x * x + v * v - 1))),
                        "phase_error": phase - omega * 2 * np.pi * cycles,
                        "model_phase": (omega - 1) * 2 * np.pi * cycles,
                        "integrator_frequency": expected - omega,
                        "estimator_error": measured - expected,
                    }
                )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=6)
    parser.add_argument("--source-counts", nargs="+", type=int, default=[10000, 100000])
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"weak": _selected(weak_modes()), "galaxies": []}
    q = rings(0.34)["disk"]
    for nr, na in ((48, 64), (128, 192), (240, 384)):
        x, m = disk_sources(nr, na)
        control = direct_field(x, m, softening=DISK[2], threads=1)
        report["galaxies"].append(
            {"disk": len(m), "direct_sheet": _error(q, control(q), disk_field(q)), "fit": _selected(galaxy(nr, na))}
        )
    report["dehnen"] = [varying_slope(g) for g in (0.0, 0.5, 0.8, 1.2, 1.5)]
    report["covariance"] = covariance()
    report["denoising"] = [
        denoising(n, 170 + seed, bar=bar)
        for n in args.source_counts
        for bar in (False, True)
        for seed in range(args.draws)
    ]
    report["spheres"] = spheres(args.source_counts, args.draws)
    report["oscillators"] = orbit_errors()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
