"""Angular convergence and memory cost for a localized softened companion.

Run with one gravity and BLAS worker. The two masses have analytic Plummer
potentials. Their direct sum also supplies the adaptive selection reference.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.compare.adaptive_scaling import _allocation, _time
from benchmarks.compare.potential_controls import spherical_field
from pynbodyext.properties import fit_adaptive_potential, fit_cylindrical_potential, potential_quality


def companion(eps, nphi, *, repeats=0):
    """Compare angular orders at fixed physical support and off-knot targets."""

    def ring(r, z, size, offset):
        a = (np.arange(size) + offset) * 2 * np.pi / size
        return np.column_stack((r * np.cos(a), r * np.sin(a), np.full(size, z)))

    azimuth = 0.381
    positions = np.array([[0, 0, 0], [8 * np.cos(azimuth), 8 * np.sin(azimuth), 0]])
    masses = np.array([1e11, 7e7])
    training = ring(8.0, 0.0, 513, 0.31)
    check = ring(8.033, 0.02, 521, 0.19)
    grid = {
        "radii": np.r_[0, 3, 6, np.linspace(7.5, 8.5, 17), 9, 10, 12],
        "heights": np.linspace(-0.5, 0.5, 9),
        "nphi": nphi,
    }
    orders = (32, 64, 96, 128)
    options = {"softening": eps, "threads": 1}
    chosen = fit_adaptive_potential(
        positions,
        masses,
        targets=training,
        validation=check,
        candidates=[dict(grid, kind="cylindrical", mmax=m) for m in orders],
        limits={"force": 0.05, "tangential": 0.10, "m2": 0.01},
        **options,
    )
    parts = [spherical_field(check - x, "plummer", eps, m) for x, m in zip(positions, masses, strict=True)]
    ref = tuple(a + b for a, b in zip(*parts, strict=True))
    q = chosen.quality
    result = {
        "softening": eps,
        "nphi": nphi,
        "selected_m": orders[q["selected"]],
        "passed": q["passed"],
        "work": q["search"],
        "orders": [],
    }
    for order in orders:
        fixed = fit_cylindrical_potential(positions, masses, mmax=order, **grid, **options)
        g = potential_quality(fixed, check, ref)["regions"]["targets"]
        band = g["angular_resolution"]
        row = {key: g[key]["p95"] for key in ("force", "tangential", "m2", "m2_phase", "density")}
        row.update(
            mmax=order,
            rms=band["residual_rms"] / band["reference_rms"],
            minimum=band["minimum_rms"] / band["reference_rms"],
            table_bytes=fixed.components[0]["coefficients"].nbytes,
        )
        if order == result["selected_m"]:
            difference = chosen.components[0]["coefficients"] - fixed.components[0]["coefficients"]
            result["independent_max"] = float(np.max(np.abs(difference)))
        if repeats:
            row.update(_profile(fixed, repeats))
        result["orders"].append(row)
    return result


def _profile(model, repeats):
    """Time the two compiled paths separately from construction."""
    a = np.arange(8192) * (2 * np.pi / 8192)
    points = np.column_stack((8.1 * np.cos(a), 8.1 * np.sin(a), 0.2 * np.cos(2 * a)))
    native = model._field("native")
    reference = model._field("numpy")
    return {
        "compile_s": _time(lambda: model._field("native"), repeats),
        "native_s": _time(lambda: native(points), repeats, 3),
        "numpy_s": _time(lambda: reference(points), repeats),
        "numpy_peak_traced_bytes": _allocation(lambda: reference(points)),
        "max_force_difference": float(np.max(np.abs(native(points)[1] - reference(points)[1]))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Use a positive repeat count.")
    cases = [
        companion(eps, nphi, repeats=args.repeat if (eps, nphi) == (0.25, 384) else 0)
        for eps in (0.25, 0.5)
        for nphi in (384, 512)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cases, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
