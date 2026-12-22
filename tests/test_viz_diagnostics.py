"""Lines of sight, slice labels and optional interpolants leave measurements unchanged."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz


def camera():
    return viz.Camera((0, 0, 0), (0, 0, 1), 4, 4, (4, 4))


def cube():
    return viz.grid(np.arange(8.0).reshape(2, 2, 2), edges=([-1, 0, 1],) * 3, axes=("z", "x", "y"), units="K")


def test_cell_labels_overlay_and_clipped_profile():
    volume = cube()
    cam = camera()
    original = volume.project(cam).data.copy()
    plane = viz.mesh_slice(volume, cam, field="values", depth="1500 pc", batch_size=3)
    assert plane.image.units.ratio("K") == 1
    np.testing.assert_array_equal(plane.cell_ids[1:3, 1:3], [[0, 2], [1, 3]])
    np.testing.assert_array_equal(plane.image.data[1:3, 1:3], [[0, 2], [1, 3]])
    assert np.all(plane.cell_ids[0] == -1)
    assert np.isnan(plane.image.data[0]).all()
    base = np.ones((4, 4, 3))
    rgba = plane.overlay(base, color="red")
    assert plane.boundaries[1, 1] and not plane.boundaries[0].any()
    np.testing.assert_array_equal(rgba[1, 1], [1, 0, 0])
    assert np.all(base == 1)
    profile = viz.ray_profile(viz.scene(volume), cam, pixel=(2, 1), fields=["values"])
    np.testing.assert_array_equal(profile.cell_ids, [2, 6])
    np.testing.assert_array_equal(profile.samples["values"], [2, 6])
    np.testing.assert_allclose(profile.depth, [1.5, 2.5])
    np.testing.assert_allclose(profile.length, [1.0, 1.0])
    np.testing.assert_allclose(profile.entry[:, 2], [-1.0, 0])
    np.testing.assert_allclose(profile.exit[:, 2], [0, 1.0])
    assert not len(viz.ray_profile(volume, cam, pixel=(0, 0)).cell_ids)
    np.testing.assert_array_equal(volume.project(cam).data, original)


def test_mesh_profile_reconstruction_and_periodic_idw():
    mesh = viz.VoronoiVolume([[0, 0, -1], [0, 0, 1]], rho=SimArray([1.0, 3.0], "K"))
    fit = mesh.with_gradients(gradients={"rho": [[0, 0, 1], [0, 0, 1]]}, limit=False)
    cam = viz.Camera([0, 0, 0.25], [0, 0, 1], 1, 4, 1)
    profile = viz.ray_profile(fit, cam, pixel=(0, 0), fields=["rho"])
    np.testing.assert_allclose(profile.samples["rho"], [1.125, 3.125])
    np.testing.assert_allclose(profile.cell_values["rho"], [1, 3])
    np.testing.assert_allclose(profile.length, [1.75, 2.25])
    assert profile.samples["rho"].units.ratio("K") == 1
    assert viz.mesh_slice(fit, cam, field="rho", depth=2.0).image.data.item() == pytest.approx(2.25)
    assert viz.mesh_slice(fit, cam, field="rho", depth=2.0, method="cell").image.data.item() == 3
    for shift in (0, 4):
        cam = viz.Camera([0, 0, shift], [0, 0, 1], 1, 4, 1)
        mesh = viz.VoronoiVolume([[0, 0, 3], [0, 0, 1]], boxsize=4, rho=[2, 6], constant=[4, 4])
        for depth, expected in [(1, 2), (2, 4), (3, 6)]:
            value = viz.mesh_slice(mesh, cam, depth=depth, field="rho", method="idw", neighbors=2)
            assert value.image.data.item() == pytest.approx(expected)
        assert viz.mesh_slice(mesh, cam, field="constant", method="idw").image.data.item() == 4


def test_diagnostic_validation():
    source, cam = cube(), camera()
    with pytest.raises(ValueError):
        viz.ray_profile(source, cam, pixel=(4, 0))
    with pytest.raises(ValueError):
        viz.mesh_slice(source, cam, depth=5)
    with pytest.raises(ValueError):
        viz.mesh_slice(source, cam, method="idw", field="values")
    with pytest.raises(ValueError):
        viz.mesh_slice(source, cam).overlay(np.ones((5, 4, 3)))


def test_idw_large_constant_and_nonconservative_interpolation():
    mesh = viz.VoronoiVolume([[0, 0, -1], [0, 0, 1]], large=[1e308, 1e308], rho=[1.0, 3.0])
    cam = viz.Camera([0, 0, 0], [0, 0, 1], 1, 2, 1)
    assert viz.mesh_slice(mesh, cam, field="large", method="idw").image.data.item() == 1e308
    # At z=-0.5, IDW weights 9:1 give 1.2 for a field whose true linear value is 1.5.
    assert viz.mesh_slice(mesh, cam, field="rho", method="idw", depth=0.5).image.data.item() == pytest.approx(1.2)
    assert mesh.project(cam, field="rho").data.item() == pytest.approx(4.0)


def test_point_smoothing_does_not_replace_the_mass_integral():
    # Unit depth, unit height. Cell widths are 1.5 and 0.5 kpc in this aperture.
    cam = viz.Camera([-0.5, 0, 0], [0, 0, 1], (2, 1), 1, (200, 1))
    mesh = viz.VoronoiVolume([[-0.5, 0, 0], [0.5, 0, 0]], rho=[1, 3])
    before = mesh.project(cam, field="rho").data
    smoothed = viz.mesh_slice(mesh, cam, field="rho", method="idw").image.data
    assert before.sum() * 0.01 == pytest.approx(3)
    assert smoothed.sum() * 0.01 > 3.05
    np.testing.assert_array_equal(mesh.project(cam, field="rho").data, before)
