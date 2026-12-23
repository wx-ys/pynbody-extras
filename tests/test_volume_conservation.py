"""Check finite-volume conservation independently of a camera's sampled pixel sum."""

import numpy as np
import pytest
from pynbody.array import SimArray
from scipy.spatial import ConvexHull, Voronoi

from pynbodyext.imaging.volume import Camera, TransferFunction, VoronoiVolume


def _slabs():
    return VoronoiVolume([[0, 0, 0], [1, 0, 0], [4, 0, 0]], rho=SimArray([1, 3, 10], "Msol kpc^-3"))


_BOX = np.array([[-1, -0.5, -0.5], [5, 0.5, 0.5]])


@pytest.mark.parametrize("fallback", [True, False])
def test_shifted_cell_conserves_its_integral_with_nonzero_limited_slope(fallback):
    cells = _slabs()
    if fallback:
        cells._index._native = None
    grad = {"rho": [[0, 0, 0], [99, 0, 0], [0, 0, 0]]}
    linear = cells.with_gradients(gradients=grad, conservative=True, bounds=SimArray(_BOX * 1e3, "pc"))
    shape = linear.cell_geometry()
    np.testing.assert_allclose(shape.volumes.in_units("kpc^3"), [1.5, 2, 2.5])
    np.testing.assert_allclose(shape.centroids[:, 0], [-0.25, 1.5, 3.75])
    np.testing.assert_allclose(shape.radii[1], np.sqrt(1.5))
    camera = Camera([1.5, 0, 0], [1, 0, 0], 0.9, 2, (3, 3))
    # The middle generator is half a kpc from the centroid. Clipping an
    # affine field at the old local limits biases this integral.
    old = cells.with_gradients(gradients=grad)
    assert old.project(camera, field="rho").data.mean() > 10
    np.testing.assert_allclose(linear.project(camera, field="rho").data, 6)
    tf = TransferFunction().constant(color="white", weight_field="rho", reference="1 Msol kpc^-3")
    np.testing.assert_allclose(linear.render(camera, tf).rgb, 6)
    half = Camera([1, 0, 0], [1, 0, 0], 0.9, 1, 1)
    assert 1 < linear.project(half, field="rho").data.item() < 3
    outside = Camera([5, 0, 0], [1, 0, 0], 0.9, 2, 1)
    with pytest.raises(ValueError, match="bounds"):
        linear.render(outside, tf)
    with pytest.raises(ValueError, match="bounds"):
        linear.project(outside, field="rho")


def test_supplied_masses_replace_means_in_physical_units_and_keep_source():
    base = _slabs()
    mass = SimArray([3, 10, 25], "1e3 Msol")
    fitted = base.with_gradients("rho", conservative=True, bounds=_BOX, cell_integrals={"rho": mass})
    np.testing.assert_allclose(fitted["rho"].in_units("Msol kpc^-3"), [2e3, 5e3, 1e4])
    mass[:] = 0
    cam = Camera([2, 0, 0], [1, 0, 0], 1, 6, 1)
    np.testing.assert_allclose(fitted.project(cam, field="rho").data, 38e3)
    np.testing.assert_array_equal(base["rho"], [1, 3, 10])
    assert not fitted["rho"].flags.writeable


def test_irregular_periodic_cell_tetrahedra_recover_individual_masses():
    rng = np.random.default_rng(19)
    sites = rng.random((42, 3))
    masses = rng.uniform(0.1, 2.0, len(sites))
    # Independent periodic tessellation from an explicit block of 27 replicas.
    shifts = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    cloud = (sites + shifts[:, None, :]).reshape(-1, 3)
    diagram = Voronoi(cloud)
    cells = VoronoiVolume(sites, boxsize=1, rho=np.ones(len(sites)))
    fit = cells.with_gradients("rho", conservative=True, cell_integrals={"rho": masses})
    variations = 0
    for i, site in enumerate(sites):
        vertices = diagram.vertices[diagram.regions[diagram.point_region[13 * len(sites) + i]]]
        faces = vertices[ConvexHull(vertices).simplices]
        volume = np.abs(np.linalg.det(faces - site)) / 6
        # An affine function integrates exactly at each tetrahedron centroid.
        samples = (faces.sum(axis=1) + site) / 4
        values = fit._sample("rho", np.full(len(samples), i), samples % 1)
        assert np.min(values) >= 0
        variations += int(np.ptp(values) > 1e-6)
        np.testing.assert_allclose(volume @ values, masses[i], rtol=3e-12)
    assert variations > 20
    np.testing.assert_allclose(fit.cell_geometry().volumes.sum(), 1)


def test_periodic_seams_and_single_cell_are_translation_invariant():
    cells = VoronoiVolume([[0.1, 0, 0], [0.8, 0, 0]], boxsize=[1, 2, 3], rho=[2, 6])
    cells._index._native = None
    shape = cells.cell_geometry()
    np.testing.assert_allclose(shape.volumes, 3)
    np.testing.assert_allclose(shape.centroids[:, 0], [0.2, 0.7])
    linear = cells.with_gradients(conservative=True, gradients={"rho": [[1, 0, 0], [-1, 0, 0]]}, limit=False)
    for offset in (-5, 0, 4):
        camera = Camera([offset + 0.45, 0, 0], [1, 0, 0], 1, 1, 1)
        np.testing.assert_allclose(linear.project(camera, field="rho").data, 4)
    corner = VoronoiVolume([[0, 0, 0]], values=[3])
    corner._index._native = None
    np.testing.assert_allclose(corner.cell_geometry(bounds=[[0, 0, 0], [1, 1, 1]]).centroids, 0.5)


def test_conservation_requires_consistent_geometry_and_integral_units():
    base = _slabs()
    for params in (
        {},
        {"bounds": _BOX, "reference_points": np.zeros((3, 3))},
        {"bounds": _BOX[::-1]},
        {"bounds": [[0, 0, 0], [1, 1, 1]]},
        {"bounds": _BOX, "cell_integrals": {"rho": SimArray([1, 2, 3], "K")}},
        {"bounds": _BOX, "cell_integrals": {"rho": [1, np.nan, 3]}},
        {"bounds": _BOX, "cell_integrals": {"temperature": [1, 2, 3]}},
    ):
        with pytest.raises(ValueError):
            base.with_gradients("rho", conservative=True, **params)
    with pytest.raises(ValueError):
        base.with_gradients("rho", bounds=_BOX)
    with pytest.raises(ValueError):
        VoronoiVolume([[0, 0, 0]], boxsize=2, rho=[1]).cell_geometry(bounds=_BOX)


def test_sparse_boundary_cell_fallback_does_not_materialize_the_whole_cloud(monkeypatch):
    from pynbodyext.imaging.volume import cells

    # A sparse boundary generator far from a long line of dense sites.
    # Only the first and last site of the line bound the isolated cell.
    x = np.r_[0.0, np.linspace(0.35, 0.45, 2500)]
    scene = VoronoiVolume(np.column_stack((x, np.zeros((len(x), 2)))), boxsize=1, rho=x)
    scene._index._native = None
    real = cells.HalfspaceIntersection
    sizes = []

    def record(planes, interior):
        sizes.append(len(planes))
        return real(planes, interior)

    monkeypatch.setattr(cells, "HalfspaceIntersection", record)
    shape = scene.cell_geometry(indices=[0])
    np.testing.assert_allclose(shape.volumes, [0.45])
    np.testing.assert_allclose(shape.centroids, [[-0.05, 0, 0]], atol=1e-12)
    assert max(sizes) < len(x)
