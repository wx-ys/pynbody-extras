"""Select a static Plummer field, replay a held-out test and screen a small orbit library."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pynbody
from pynbody import units
from pynbody.array import SimArray

from pynbodyext import properties as p
from pynbodyext.calculate import Pipeline

MASS = 1.0e10
SCALE = 2.0
GM = MASS * units.G.in_units("kpc km^2 s^-2 Msol^-1")


def sources():
    """Draw independent directions and stratify enclosed mass in an analytic sphere."""
    n = 8192
    rng = np.random.default_rng(173)
    u = (np.arange(n) + 0.5) / n
    radius = SCALE / np.sqrt(u ** (-2 / 3) - 1)
    direction = rng.standard_normal((n, 3))
    sim = pynbody.new(dm=n)
    sim["pos"] = SimArray(direction * (radius / np.linalg.norm(direction, axis=1))[:, None], "kpc")
    sim["mass"] = SimArray(np.full(n, MASS / n), "Msol")
    return sim


def reference(q):
    """Analytic smooth field in kpc, km/s and solar masses."""
    d = SCALE**2 + (q * q).sum(axis=1)
    phi = -GM / np.sqrt(d)
    force = (phi / d)[:, None] * q
    rho = 3 * MASS * SCALE**2 / (4 * np.pi * d**2.5)
    return phi, force, rho


def recipe(particles):
    """Keep search and validation rings separate in radius and angle."""
    sample = p.potential_targets(SCALE, nphi=12)
    validation = p.potential_targets(1.04 * SCALE, nphi=17, phase=0.51)
    if particles:
        return p.AdaptiveExpansion(
            sample,
            softening="220 pc",
            validation=validation,
            limits={"force": 0.05, "tangential": 0.25, "m2": 0.2},
            threads=1,
        )
    q = np.concatenate((*sample.values(), *validation.values()))
    candidates = [
        {"basis": basis, "scale_radius": a, "nmax": n, "lmax": l, "shrinkage": s}
        for basis in ("hernquist", "plummer")
        for a in (1.0, 2.0, 4.0)
        for n, l, s in ((0, 0, 0.0), (4, 2, 0.0), (4, 2, 1.0))
    ]
    return p.AdaptiveExpansion(
        sample,
        validation=validation,
        goal="smooth",
        reference=reference(q),
        candidates=candidates,
        protect=(1, 2),
        max_terms=45,
        limits={"force": 0.01, "density": 0.03, "mass": 0.01},
        frame="centred sphere",
    )


def candidate_rows(decision):
    """Export the example's single-component menu with regional selection errors."""
    menu = decision["source"]["all"]["candidates"]
    for i, row in enumerate(decision["candidates"]):
        settings = menu[row["choices"][0]]
        yield {
            "candidate": i,
            "selected": i == decision["selected"],
            "pareto": i in decision["pareto"],
            "selection_passed": row["passed"],
            **{key: row[key] for key in ("terms", "fit_work", "evaluation_work", "score", "missing")},
            **{
                key: settings.get(key)
                for key in (
                    "kind",
                    "basis",
                    "scale_radius",
                    "nmax",
                    "lmax",
                    "symmetry",
                    "nphi",
                    "mmax",
                    "theta",
                    "shrinkage",
                )
            },
            "R_knots": len(settings.get("radii", ())),
            "z_knots": len(settings.get("heights", ())),
            **{
                f"{region}_{metric}_p95": values[metric]
                for region, values in row["regions"].items()
                for metric in ("force", "tangential", "m2", "vertical")
            },
        }


def run(output, particles=False):
    """Write the model, all cost comparisons and a machine-readable decision."""
    sim = sources()
    fit = recipe(particles)
    graph = Pipeline({"model": fit, "report": p.PotentialQuality(source=fit)})
    result = graph(sim)
    model = result["model"]
    decision = model.quality
    output.mkdir(parents=True, exist_ok=False)
    model.save(output / "field.npz")
    saved = p.PotentialModel.load(output / "field.npz")
    replay = p.replay_quality(saved)
    np.testing.assert_allclose(replay["score"], result["report"]["score"], rtol=1e-10)
    with (output / "candidates.csv").open("w", encoding="utf-8", newline="") as stream:
        rows = list(candidate_rows(decision))
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "goal": decision["goal"],
        "passed": decision["passed"],
        "field_id": decision["field_id"],
        "search": decision["search"],
        "winner": decision["selected"],
        "pareto": decision["pareto"],
        "selection_passed": decision["selection"]["passed"],
        "reference_passed": decision["reference"]["passed"],
        "validation": replay,
    }
    if report["passed"]:
        # Launch two planar tracers only after the spatial comparison.
        pos = np.array([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        vel = np.zeros_like(pos)
        vel[:, 1] = np.sqrt(-pos[:, 0] * np.asarray(saved.acceleration(pos))[:, 0])
        coarse = saved.integrate(pos, vel, dt=0.5, steps=3200)
        fine = saved.integrate(pos, vel, dt=0.25, steps=6400)
        lines = coarse.frequency_map(min_cycles=2.0, classify=True)
        stability = lines.relation_stability((1, -1, 0), fine.frequency_map(min_cycles=2.0))
        report["orbits"] = {
            "inside_envelope": fine.in_sample_bounds.tolist(),
            "max_energy_drift": float(np.max(fine.max_relative_error)),
            "one_to_one_candidates": stability["stable"].tolist(),
            "tidal_step_change": saved.tidal_diagnostics(pos, step="1 pc")["step_error"].tolist(),
        }
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Selected", report["winner"], "from", report["search"]["evaluated"], "candidates")
    print("Validation force P95", {k: v["force"]["p95"] for k, v in replay["regions"].items()})
    print("Accepted" if report["passed"] else "Budget missed. Inspect summary.json before using the field.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the model and reports")
    parser.add_argument("--particles", action="store_true", help="Fit finite softened particles using native gravity")
    options = parser.parse_args()
    run(options.output, options.particles)
