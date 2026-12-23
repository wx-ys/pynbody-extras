"""Independent checks on actual AREPO cells, stellar populations and attenuation."""

import numpy as np
import pynbody
import pytest
from scipy.spatial import ConvexHull

from pynbodyext.imaging.volume import VoronoiVolume
from pynbodyext.imaging.volume.cells import _vertices


@pytest.mark.data
def test_agora_cell_geometry_on_a_subset_uses_complete_periodic_domain(_test_data):
    sim = pynbody.load(_test_data / "arepo" / "agora_100.hdf5")
    sim.physical_units()
    gas = sim.gas
    base = VoronoiVolume.from_gas(gas, "rho", boxsize=sim.properties["boxsize"])
    ids = np.random.default_rng(61).choice(len(gas), 50, replace=False)
    expected = np.asarray(gas["mass"][ids]) / np.asarray(gas["rho"][ids])
    shape = base.cell_geometry(indices=ids)
    np.testing.assert_allclose(shape.volumes, expected, rtol=1e-8)
    base._index._native = None
    reference = base.cell_geometry(indices=ids)
    np.testing.assert_allclose(shape.centroids, reference.centroids, rtol=1e-11)
    np.testing.assert_allclose(shape.volumes, reference.volumes, rtol=1e-9)


@pytest.mark.data
def test_agora_stellar_example_preserves_mass_and_reddens(_test_data):
    from native_helpers import require_native

    from examples.render_stellar_dust import load_population_scene, render_pair

    require_native()
    source = _test_data / "arepo" / "agora_100.hdf5"
    with pytest.warns(UserWarning, match="SSP grids"):
        scene, masses = load_population_scene(source)
    gas = scene.gas
    cells = gas.cell_geometry()
    assert len(cells.volumes) == 119065
    np.testing.assert_allclose(np.asarray(cells.volumes).sum(), np.prod(gas._index.side), rtol=3e-13)
    # Construct an independent tessellation by intersecting site bisectors.
    # Integrate over tetrahedra using a different interior vertex.
    ids = np.random.default_rng(51).choice(len(masses), 64, replace=False)
    variable = 0
    for i in ids:
        vertices = _vertices(gas._index, int(i), None)
        inside = vertices.mean(axis=0)
        faces = vertices[ConvexHull(vertices).simplices]
        v = np.abs(np.linalg.det(faces - inside)) / 6
        points = gas._index.sites[i] + (faces.sum(axis=1) + inside) / 4
        density = gas._sample("rho", np.full(len(v), i), points)
        assert np.min(density) >= 0
        variable += int(np.ptp(density) > 0)
        np.testing.assert_allclose(v @ density, masses[i], rtol=1e-8)
    assert variable > 20
    intrinsic, attenuated = render_pair(source, scene, width=64)
    total = intrinsic.rgb.sum(axis=(0, 1))
    fraction = attenuated.rgb.sum(axis=(0, 1)) / total
    assert 0 < fraction[2] < fraction[1] < fraction[0] < 1
    assert np.all(attenuated.rgb <= intrinsic.rgb * (1 + 1e-12))
    np.testing.assert_allclose(intrinsic.transmittance, attenuated.transmittance)
