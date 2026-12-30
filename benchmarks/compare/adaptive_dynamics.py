"""Follow composite-field errors into trajectories, tides and assigned stellar components.

The reference uses exact circular motion and the midplane Hessian of the
analytic field. No fitted orbit, interpolated circular curve or derivative
stencil supplies a target value. Run from the repository root.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pynbody
from pynbody.array import SimArray

from benchmarks.compare.potential_controls import BULGE, DISK, HALO, composite_field, composite_sources, rings
from pynbodyext.kernels.orbit_units import GRAVITY, KPC_PER_MYR
from pynbodyext.properties import StellarKinematics, fit_adaptive_potential, integrate_orbit

RADII = np.array([0.4, 0.65, 1.1, 1.55, 2.15, 2.9, 3.6])
CIRCULARITIES = np.array([-1, -0.9, -0.72, -0.701, -0.699, -0.68, -0.2, 0, 0.2, 0.68, 0.699, 0.701, 0.72, 0.9, 1])


def circular_reference(r=RADII):
    """Use radial, azimuthal and vertical second derivatives along the x axis."""
    q = np.zeros((len(r), 3))
    q[:, 0] = r
    bulge, b = BULGE
    disk, a, eps = DISK
    halo, h = HALO
    H = np.zeros((len(r), 3, 3))
    H[:, 0, 0] = -2 * bulge / (r + b) ** 3
    H[:, 1, 1] = H[:, 2, 2] = bulge / (r * (r + b) ** 2)
    for mass, scale, ratio in ((halo, h, 1.0), (disk, a + eps, (a + eps) / eps)):
        d = r**2 + scale**2
        H[:, 0, 0] += mass * (scale**2 - 2 * r**2) / d**2.5
        H[:, 1, 1] += mass / d**1.5
        H[:, 2, 2] += ratio * mass / d**1.5
    H *= GRAVITY
    return q, np.sqrt(H[:, 1, 1]), -H


def tracers():
    """At fixed E_c(R), v_phi/v_c gives the known equal-energy circularity."""
    q, omega, _ = circular_reference()
    x = np.repeat(q, len(CIRCULARITIES), axis=0)
    speed = np.repeat(omega * RADII, len(CIRCULARITIES))
    target = np.tile(CIRCULARITIES, len(q))
    v = np.zeros_like(x)
    v[:, 0] = speed * np.sqrt(1 - target**2)
    v[:, 1] = speed * target
    sim = pynbody.new(star=len(x))
    sim["pos"] = SimArray(x, "kpc")
    sim["vel"] = SimArray(v, "km s^-1")
    sim["mass"] = SimArray(np.ones(len(x)), "Msol")
    sim["iord"] = np.arange(len(x))
    return sim, target


def fields():
    """Keep the spherical components and the source quadrature fixed."""
    xyz, mass, parts = composite_sources()
    discs = parts["disk"]["candidates"]
    for name, choices in (("scf", discs[:1]), ("coarse", discs[1:2]), ("adaptive", discs)):
        selected = {**parts, "disk": {**parts["disk"], "candidates": choices}}
        yield (
            name,
            fit_adaptive_potential(
                xyz,
                mass,
                components=selected,
                goal="smooth",
                reference=composite_field,
                targets=rings(),
                validation=rings(0.34),
                limits={"vertical": 0.03, "force": 0.01},
            ),
        )


def stellar_and_tidal(model):
    """Measure stellar and tidal sensitivity including estimates that miss the specified budget."""
    sim, target = tracers()
    features = StellarKinematics(potential=model, axis=(0, 0, 1), nphi=16, radii=tuple(np.geomspace(0.01, 5.95, 512)))(
        sim
    )
    components = features.decompose("circularity")
    desired = np.where(target > 0.7, "disk", np.where(target < -0.7, "counter_disk", "spheroid"))
    assigned = np.array((*components.names, "unclassified"))[components.labels]
    delta = np.abs(features.epsilon[features.valid] - target[features.valid])
    q, _, truth = circular_reference()
    result = model.tidal_diagnostics(q, step=1e-4)
    diff = np.asarray(result["tensor"]) - truth
    e = np.linalg.norm(diff, axis=(1, 2)) / np.linalg.norm(truth, axis=(1, 2))
    return {
        "accepted": model.quality["passed"],
        "stellar_count": len(target),
        "valid": int(features.valid.sum()),
        "epsilon_p95": float(np.percentile(delta, 95)),
        "label_difference": int(np.count_nonzero(assigned != desired)),
        "tidal_relative": e.tolist(),
        "tidal_p95": float(np.percentile(e, 95)),
        "step_change_p95": float(np.percentile(result["step_error"], 95)),
    }


def _analytic(q):
    return composite_field(q)[:2]


def circles(field, duration, dt):
    """Start identical circular initial states in all fields, retaining the actual phase winding."""
    q, omega, _ = circular_reference()
    v = np.zeros_like(q)
    v[:, 1] = RADII * omega
    orbit = integrate_orbit(field, q, v, dt=dt, steps=round(duration / dt))
    x, y = np.asarray(orbit.position)[..., :2].transpose(2, 0, 1)
    phase = np.unwrap(np.arctan2(y, x), axis=0)[-1] - duration * KPC_PER_MYR * omega
    lines = orbit.frequency_map(min_cycles=1.0, n_terms=2, classify=True)
    change = np.abs(np.asarray(lines.omega)[:, :2] / omega[:, None] - 1)
    stable = lines.relation_stability((1, -1, 0))
    return {
        "duration_myr": duration,
        "dt_myr": dt,
        "energy_max": float(np.max(orbit.max_relative_error)),
        "phase_rad": phase.tolist(),
        "phase_max": float(np.max(np.abs(phase))),
        "finite_xy": int(np.isfinite(change).all(axis=1).sum()),
        "frequency_p95": float(np.nanpercentile(change, 95)),
        "stable_11": int(stable["stable"].sum()),
        "classified": int(np.count_nonzero(lines.family != "unclassified")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = {}
    for name, field in {"analytic": _analytic, **dict(fields())}.items():
        report = {} if name == "analytic" else stellar_and_tidal(field)
        report["tracks"] = [circles(field, t, dt) for t in (256, 768) for dt in (0.4, 0.2)]
        if name != "analytic":
            for measured, exact in zip(report["tracks"], output["analytic"]["tracks"], strict=True):
                change = np.subtract(measured["phase_rad"], exact["phase_rad"])
                measured["field_phase_max"] = float(np.max(np.abs(change)))
        output[name] = report
        args.output.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
