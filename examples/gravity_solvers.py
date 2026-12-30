"""Compare fixed gravity fields against matched references on a synthetic cube.

Run from the project root with the native extension installed. No catalogue,
external volume, network connection or input files are required.
"""

import argparse

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.gravity import Gravity, KernelKind, prepare_gravity


def _report(method, result, reference):
    """Report both absolute and normwise errors in G = M = L = 1 units."""
    delta = np.linalg.norm(result.acceleration - reference.acceleration, axis=1)
    scale = np.linalg.norm(reference.acceleration)
    relative = np.linalg.norm(delta) / scale
    print(f"{method:>13}  {relative:10.3e}  {np.quantile(delta, 0.95):10.3e}  {delta.max():10.3e}")
    return float(relative)


def _mesh_mode(threads):
    """Check the force and potential signs on a resolved periodic density."""
    n = 16
    sites = np.indices((n, n, n)).reshape(3, -1).T / n
    k = 2 * np.pi
    amplitude = 0.25
    # The mass of each cell is its density times its volume.
    masses = (1 + amplitude * np.cos(k * sites[:, 0])) / n**3
    probes = np.zeros((n, 3))
    probes[:, 0] = np.arange(n) / n
    # These are samples of the continuous grid field. Even at grid nodes
    # we do not remove the mass in the cell at the probe.
    mesh = Gravity(sites, masses)
    field = mesh.solve(probes, method="pm", mesh=n, box_size=1.0, assignment="cic", threads=threads)
    phase = k * probes[:, 0]
    phi = -4 * np.pi * amplitude * np.cos(phase) / k**2
    ax = -4 * np.pi * amplitude * np.sin(phase) / k
    np.testing.assert_allclose(field.potential, phi, rtol=0, atol=1e-13)
    np.testing.assert_allclose(field.acceleration[:, 0], ax, rtol=0, atol=1e-13)
    np.testing.assert_allclose(field.acceleration[:, 1:], 0, atol=1e-13)
    print("PM Fourier mode, max |dax|", np.max(np.abs(field.acceleration[:, 0] - ax)))


def run(*, threads: int = 1) -> dict[str, float]:
    """Evaluate both boundary conditions and a detached field with physical units."""
    rng = np.random.default_rng(150)
    n = 2048
    x = rng.random((n, 3))
    m = rng.lognormal(0, 0.5, n)
    m /= m.sum()
    h = rng.uniform(0.001, 0.005, n)
    g = Gravity(x, m, h, KernelKind.Spline, multipole_order=5)
    points = rng.random((96, 3))
    errors = {}
    print("       method    L2 ratio    p95 |da|    max |da|")

    # First interpret these particles as an isolated system.
    isolated = g.solve(points, method="direct", threads=threads)
    for method in ("tree", "fmm"):
        field = g.prepare(method, theta=0.45, threads=threads)
        result = field.evaluate(points)
        errors[method] = _report(method, result, isolated)
        if method == "fmm":
            self_force = field.evaluate(quantities="acceleration")
            assert self_force.diagnostics["symmetric_walk"]
            print("     net force", np.linalg.norm(m @ self_force.acceleration))

    # Now the synthetic cube is the complete repeating distribution.
    # The reference has a different potential gauge from the isolated run.
    periodic = g.solve(points, method="ewald", box_size=1.0, tolerance=1e-13, threads=threads)
    for method in ("tree_ewald", "fmm_ewald", "p3m", "treepm", "fmmpm"):
        grid = {} if method in ("tree_ewald", "fmm_ewald") else {"mesh": 48, "assignment": "pcs"}
        field = g.prepare(method, box_size=1.0, theta=0.45, threads=threads, **grid)
        result = field.evaluate(points)
        errors[method] = _report(method, result, periodic)
        shifted = field.evaluate(points + [1.0, 0.0, -1.0], quantities="acceleration")
        np.testing.assert_allclose(shifted.acceleration, result.acceleration, rtol=2e-9, atol=2e-9)

    # Match source rows explicitly. A repeated target is allowed.
    rows = np.array([2, 7, 2])
    ref = g.solve(
        x[rows],
        method="ewald",
        box_size=1.0,
        threads=threads,
        source_indices=rows,
        target_softening=h[rows],
        quantities=("potential", "tidal"),
    )
    print("  matched phi", ref.potential[:2])
    print("  tidal trace", np.trace(ref.tidal, axis1=1, axis2=2)[:2])

    # The unit-bearing adapter stores the original snapshot epoch.
    sim = pynbody.new(dm=n)
    sim.properties.update(a=0.5, h=0.7)
    sim["pos"] = SimArray(20 * x, "kpc a h^-1")
    sim["mass"] = SimArray(m * 1e10, "Msol")
    fixed = prepare_gravity(
        sim,
        softening=20 * h,
        kernel=KernelKind.Spline,
        method="treepm",
        mesh=48,
        box_size=20,
        assignment="pcs",
        threads=threads,
    )
    r = fixed.evaluate(SimArray([[2000.0, 0.0, 500.0]], "pc"))
    print("  physical ax", r.acceleration[0, 0], r.acceleration.units)
    assert np.isfinite(r.acceleration).all()
    _mesh_mode(threads)
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    run(**vars(parser.parse_args()))
