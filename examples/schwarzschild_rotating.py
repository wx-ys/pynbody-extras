"""Test a stationary tracer in a rotating triaxial oscillator against its analytic density and LOSVD."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from pynbodyext import viz
from pynbodyext.analysis import schwarzschild as sc

FREQUENCIES = np.array([68.0, 105.0, 149.0])  # km/s/kpc
PATTERN = 32.0
SIGMA = 55.0  # km/s
MASS = 2.5e9
ML = 2.5
LIGHT = MASS / ML
K = FREQUENCIES**2
EFFECTIVE = K - np.array([PATTERN**2, PATTERN**2, 0])
WIDTHS = SIGMA / np.sqrt(EFFECTIVE)
FIELD_ID = "rotating-quadratic/68-105-149/v1"


def potential(q):
    return 0.5 * np.sum(q**2 * K, axis=1), -q * K


def library(path):
    # Draw a broad library independent of the width of the target population.
    points = ndtri(qmc.Sobol(6, seed=111).random_base2(9))
    sites = points[:, :3] * np.array([1.3, 0.8, 0.55])
    relative = points[:, 3:] * 80.0
    jacobi = 0.5 * np.sum(sites**2 * EFFECTIVE + relative**2, axis=1)
    starts = sc.start_space(
        potential, sites, jacobi, direction=relative, pattern_speed=PATTERN, start=-11.0, phase=0.6, field_id=FIELD_ID
    )
    lib = sc.build_library(
        potential,
        starts,
        field_id=FIELD_ID,
        dt=0.5,
        steps=4096,
        stride=2,
        path=path,
        batch_size=128,
        method="yoshida4",
        max_samples=None,
    )
    assert lib.valid.all() and lib.invariant == "jacobi"
    print(f"Maximum relative Jacobi drift {lib.max_relative_error.max():.3g}")
    return lib


def intrinsic(lib):
    # Integrate the stationary Gaussian density directly over each physical cell.
    axes = tuple(s * np.linspace(-3.0, 3.0, 7) for s in WIDTHS)
    cells = lib.intrinsic(axes, moments=False)
    fx, fy, fz = [np.diff(ndtr(e / s)) for e, s in zip(axes, WIDTHS, strict=True)]
    mass = MASS * np.einsum("i,j,k->ijk", fx, fy, fz)
    volume = np.einsum("i,j,k->ijk", *map(np.diff, axes))
    block = cells.constraint("density", mass / volume, error=MASS * 2e-4 / volume)
    return cells, mass, block


def detector(lib, los):
    # Look along +x or +y with +z up. In both views the LOS mean at horizontal
    # coordinate h is -PATTERN*h. Include both finite pixel size and slab depth.
    horizontal, height, depth = WIDTHS[1 - los], WIDTHS[2], WIDTHS[los]
    camera = viz.Camera([0, 0, 0], np.eye(3)[los], (6 * horizontal, 6 * height), 6 * depth, (10, 8), north=[0, 0, 1])
    edges = np.linspace(-195.0, 195.0, 16)
    view = lib.project(camera, velocity_edges=edges, mass_to_light=ML)
    x, z = map(np.asarray, camera.edges)
    # One-dimensional Gauss-Legendre quadrature across each horizontal pixel.
    node, weight = np.polynomial.legendre.leggauss(24)
    half = np.diff(x)[:, None] / 2
    h = x[:-1, None] + half * (1 + node)
    probability = weight * half * np.exp(-0.5 * (h / horizontal) ** 2) / (horizontal * np.sqrt(2 * np.pi))
    vertical = LIGHT * np.diff(ndtr(z / height)) * (ndtr(3.0) - ndtr(-3.0))
    mean = -PATTERN * h
    data = {}
    for key, response in (("F", 1.0), ("Fv", mean), ("Fv2", SIGMA**2 + mean**2)):
        data[key] = np.outer(vertical, (probability * response).sum(axis=1))
    channels = np.diff(ndtr((edges - mean[..., None]) / SIGMA), axis=-1)
    data["losvd"] = np.einsum("y,xq,xqv->yxv", vertical, probability, channels)
    return view, data


def run(output: Path):
    """Compare a density fit with two joint fits. Always reserve the +x detector."""
    output.mkdir(parents=True)
    lib = library(output / "library.h5")
    cells, mass, density = intrinsic(lib)
    view, target = detector(lib, 1)
    other, actual = detector(lib, 0)
    cells.save(output / "cells.h5")
    view.save(output / "side.h5")
    other.save(output / "end.h5")
    np.savez(
        output / "analytic.npz",
        mass=mass,
        **{"side_" + key: value for key, value in target.items()},
        **{"end_" + key: value for key, value in actual.items()},
    )
    rows = [view.constraint(k, target[k], error=2e-4 * LIGHT * SIGMA**i) for i, k in enumerate(("F", "Fv", "Fv2"))]
    hist = view.constraint("losvd", target["losvd"], error=5e-5 * LIGHT)
    validation = other.constraint("losvd", actual["losvd"], error=5e-5 * LIGHT)
    solutions = []
    for mode, data in (("density", ()), ("moments", rows), ("losvd", (hist,))):
        # The coupled moment rows need the default precision to pass the
        # first-order check reliably across different reduction orders.
        solution = lib.fit(density, *data, total_mass=MASS, regularization=32 * lib.n_columns / MASS**2)
        solution.save(output / f"fit-{mode}.h5")
        solutions.append(solution)
        model = other.predict(solution)
        model.save(output / f"prediction-{mode}.h5")
        # Report extensive errors relative to the whole population. Neither the
        # finite detector nor the velocity channels are normalized to unit sum.
        dm = np.abs(np.asarray(cells.predict(solution).F) - mass).sum() / MASS
        dv = np.abs(np.asarray(model.Fv) - actual["Fv"]).sum() / (LIGHT * SIGMA)
        dh = np.abs(np.asarray(model.losvd) - actual["losvd"]).sum() / LIGHT
        print(f"{mode:9}   cell mass {dm:.4f}   held-out Fv {dv:.4f}   held-out LOSVD {dh:.4f}")
    comparison = sc.compare_fits(*solutions, validation=[validation])
    comparison.save(output / "comparison.h5")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the experiment.")
    run(parser.parse_args().output)
