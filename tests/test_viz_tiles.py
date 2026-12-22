"""Detector tiling uses the full source, original rays and one global stellar footprint."""

from dataclasses import replace

import h5py
import numpy as np
import pytest

from pynbodyext import viz


def camera(kind):
    center = (0, 0, 0)
    normal = (0.1, 0.25, 1)
    if kind == "perspective":
        return viz.Camera.perspective(center, normal, (95, 73), 3, (11, 9))
    if kind == "orthographic":
        return viz.Camera(center, normal, (4, 3), 4, (11, 9))
    if kind == "panorama":
        return viz.Camera.panorama(center, normal, 3, (11, 9))
    return viz.Camera.fisheye(center, normal, 3, 11)


def source(mesh):
    if mesh:
        sites = np.indices((2, 2, 2)).reshape(3, -1).T - 0.5
        gas = viz.VoronoiVolume(sites, rho=1 + np.arange(8.0), boxsize=2.0)
        return gas.with_gradients(gradients={"rho": np.tile([0.1, 0.2, 0.3], (8, 1))}, limit=False)
    return viz.grid({"rho": np.arange(8.0).reshape(2, 2, 2)}, edges=([-2, 0, 2],) * 3)


def request(cam):
    tf = viz.TransferFunction().constant(color="darkred").opacity("rho", reference=10)
    return viz.view(cam).integral("rho", name="gas/column").coverage("rho").render(tf, bands=("i", "r", "g"))


@pytest.mark.parametrize("mesh", [False, True])
@pytest.mark.parametrize("kind", ["orthographic", "perspective", "fisheye", "panorama"])
def test_resume_matches_whole_frame(tmp_path, kind, mesh):
    cam = camera(kind)
    stars = viz.StellarLayer([[0.1, -0.1, 1], [0.2, 0.5, 1.5]], [[0.5, 3, 0.1], [3, 0.2, 0.4]])
    value = viz.scene(viz.JointScene(source(mesh), stars))
    view = request(cam)
    expected = value.observe(view)
    path = tmp_path / "detector.h5"
    partial = viz.write_tiles(path, value, view, tile_shape=(4, 5), max_tiles=2)
    assert not partial.complete and partial.completed == 2 and partial.total == 9
    with pytest.raises(ValueError, match="ncomplete"):
        viz.read_tiles(path)
    with pytest.raises(FileExistsError):
        viz.write_tiles(path, value, view, tile_shape=(4, 5))
    with pytest.raises(ValueError, match="match"):
        viz.write_tiles(path, value, replace(view, bands=("a", "b", "c")), tile_shape=(4, 5), resume=True)
    with h5py.File(path, "r") as f:
        assert f["completed"][...].sum() == 2
        assert f["rgb"].chunks == (4, 5, 3)
    done = viz.write_tiles(path, value, view, tile_shape=(4, 5), batch_size=7, resume=True)
    assert done.complete and done.completed == 9
    for result in (viz.read_tiles(path), viz.HDF5Storage(tmp_path).read(done.as_ref())):
        assert result.camera == expected.camera
        assert result.transfer == expected.transfer
        assert result.geometry == expected.geometry
        assert result.bands.bands == ("i", "r", "g")
        for key in expected.images:
            actual, ref = result.image(key), expected.image(key)
            np.testing.assert_allclose(actual.data, ref.data, rtol=1e-12, atol=1e-12)
            assert actual.units == ref.units and actual.label == ref.label
            np.testing.assert_array_equal(actual.x_edges, ref.x_edges)
        for key in ("rgb", "coverage", "transmittance"):
            np.testing.assert_allclose(getattr(result.to_frame(), key), getattr(expected.to_frame(), key), atol=1e-12)


def test_changed_inputs_and_invalid_configuration(tmp_path):
    cam = camera("orthographic")
    grid = source(False)
    view = viz.view(cam).mean("rho")
    path = tmp_path / "column.h5"
    with pytest.raises(ValueError):
        viz.write_tiles(path, grid, view, tile_shape=(True, 2))
    viz.write_tiles(path, grid, view, tile_shape=(4, 5), max_tiles=1)
    grid["rho"][1, 1, 1] += 1
    with pytest.raises(ValueError, match="match"):
        viz.write_tiles(path, grid, view, tile_shape=(4, 5), resume=True)
    grid["rho"][1, 1, 1] -= 1
    viz.write_tiles(path, grid, view, tile_shape=(4, 5), resume=True)
    assert viz.read_tiles(path).bands is None
    tf = viz.TransferFunction().constant(color="steelblue")
    done = viz.write_tiles(tmp_path / "rgb.h5", grid, viz.view(cam).render(tf))
    rgb = viz.read_tiles(done.path)
    assert not rgb.images and rgb.bands is not None
    np.testing.assert_allclose(rgb.to_frame().rgb, grid.render(cam, tf).rgb)


def test_reject_altered_dataset_layout(tmp_path):
    view = viz.view(camera("perspective")).mean("rho")
    grid = source(False)
    path = tmp_path / "layout.h5"
    progress = viz.write_tiles(path, grid, view, tile_shape=(4, 5), max_tiles=1)
    with pytest.raises(ValueError, match="ncomplete"):
        progress.as_ref()
    with h5py.File(path, "r+") as file:
        del file["map_0"]
        file.create_dataset("map_0", (9, 11), dtype="i4")
    with pytest.raises(ValueError, match="layout"):
        viz.write_tiles(path, grid, view, tile_shape=(4, 5), resume=True)


def test_fisheye_star_tiles_do_not_allocate_full_detector(tmp_path, monkeypatch):
    cam = camera("fisheye")
    stars = viz.StellarLayer([[0.1, 0, 1]], [[3, 1, 0]])
    detector = viz.Camera.valid_pixels

    def checked(self):
        assert self.resolution != cam.resolution
        return detector.__get__(self)

    monkeypatch.setattr(viz.Camera, "valid_pixels", property(checked))
    joint = viz.JointScene(source(False), stars)
    progress = viz.write_tiles(tmp_path / "stars.h5", joint, request(cam), tile_shape=(4, 5))
    assert progress.complete
