"""Compare reference point interpolation and conservative gridding on small Voronoi meshes.

The Sibson and linear Delaunay probes deliberately rebuild tiny geometries.
The latter tests the scalar interpolation step of DTFE given a known density
at each site. The final comparison estimates both density fields from the same site masses.
"""

from itertools import product
from time import perf_counter

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from pynbodyext import viz


def volumes(sites, periodic):
    """Use the package's cell clipping kernel with a generous finite test box."""
    bounds = None if periodic else ([-4] * 3, [5] * 3)
    mesh = viz.VoronoiVolume(sites, boxsize=1 if periodic else None, rho=np.ones(len(sites)))
    return np.asarray(mesh.cell_geometry(bounds=bounds).volumes)


def sibson(sites, fields, points, periodic):
    """Reference weights equal each cell's volume loss divided by the inserted volume."""
    old = volumes(sites, periodic)
    samples = []
    for point in points:
        distance = sites - point
        if periodic:
            distance -= np.rint(distance)
        hits = np.flatnonzero(np.all(distance == 0, axis=1))
        if len(hits):
            samples.append(fields[hits[0]])
            continue
        after = volumes(np.vstack((sites, point)), periodic)
        weights = (old - after[:-1]) / after[-1]
        np.testing.assert_allclose(weights.sum(), 1, atol=1e-9, rtol=0)
        if weights.min() < -1e-9:
            raise ValueError("Cell volume increased after inserting a generator.")
        samples.append(weights @ fields)
    return np.stack(samples)


def linear(sites, fields, points, periodic):
    """Interpolate supplied scalar values on a Delaunay triangulation."""
    if periodic:
        shifts = np.array(list(product((-1, 0, 1), repeat=3)))
        sites = (sites[None] + shifts[:, None]).reshape(-1, 3)
        fields = np.tile(fields, (len(shifts), 1))
        points = points % 1
    result = LinearNDInterpolator(sites, fields)(points)
    if not np.all(np.isfinite(result)):
        raise ValueError("Sample outside the convex hull.")
    return result


def inverse_distance(sites, fields, points, periodic):
    """Use the same eight-neighbor sampling kernel as mesh_slice."""
    from pynbodyext.viz.diagnostics import _idw

    mesh = viz.VoronoiVolume(sites, boxsize=1 if periodic else None, a=fields[:, 0], b=fields[:, 1])
    return np.column_stack([_idw(mesh, points, name, 8, 2.0) for name in ("a", "b")])


def run():
    """Check constants, an interior affine field, one periodic shift and a mass estimate."""
    rng = np.random.default_rng(4821)
    interior = rng.uniform(0.25, 0.75, (12, 3))
    corners = np.array(list(product((0, 1), repeat=3)))
    finite = np.vstack((corners, interior))
    slope = np.array([2.0, -0.7, 1.2])
    samples = rng.uniform(0.27, 0.73, (12, 3))
    affine = np.column_stack([np.ones(len(finite)), 2 + finite @ slope])
    torus = rng.uniform(0.0, 1.0, (15, 3))
    fields = np.column_stack([np.ones(len(torus)), rng.uniform(1, 15, len(torus))])
    reference_mass = volumes(torus, True) @ fields[:, 1]
    points = np.array(list(product((np.arange(6) + 0.5) / 6, repeat=3)))
    for method in (inverse_distance, linear, sibson):
        values = method(finite, affine, samples, False)
        np.testing.assert_allclose(values[:, 0], 1, rtol=0, atol=1e-9)
        error = np.max(np.abs(values[:, 1] - (2 + samples @ slope)))
        if method is not inverse_distance:
            np.testing.assert_allclose(error, 0, atol=1e-9)
        start = perf_counter()
        estimates = method(torus, fields, points, True)
        milliseconds = (perf_counter() - start) * 1000
        np.testing.assert_allclose(estimates[:, 0], 1, rtol=0, atol=1e-9)
        shifted = method(torus, fields, points[:3] + [1, -1, 0], True)
        np.testing.assert_allclose(shifted, estimates[:3], rtol=1e-9)
        bias = estimates[:, 1].mean() / reference_mass - 1
        print(f"{method.__name__:18} affine max {error:.3g}   sampled mass {bias:+.3%}   {milliseconds:.3f} ms")


def mass_check():
    """Check the two public samplers and their per-site corrections on a rectangular torus."""
    rng = np.random.default_rng(4321)
    box = np.array([1.0, 2.0, 3.0])
    sites = rng.random((140, 3)) * box
    mass = rng.uniform(1, 100, len(sites))
    source = viz.VoronoiVolume(sites, mass=mass, boxsize=box)
    queries = rng.random((256, 3)) * box
    for method in ("natural_neighbor", "dtfe"):
        model = viz.interpolate(source, method=method, mass="mass")
        np.testing.assert_allclose(model.sample(queries), model.sample(queries + 3 * box), rtol=1e-10)
        for size in (4, 12):
            for conservative in (False, True):
                grid = viz.resample(model, resolution=size, conservative=conservative)
                total = np.asarray(grid["values"]).sum() * box.prod() / size**3
                if conservative:
                    np.testing.assert_allclose(total, mass.sum(), rtol=2e-12, atol=0)
                mode = "conservative" if conservative else "centers"
                print(f"{method:18} {size:2}³   {mode:12}   relative mass error {total / mass.sum() - 1:+.4e}")


if __name__ == "__main__":
    run()
    mass_check()
