"""Solid-angle geometry, star placement and storage for all-sky cameras."""

import json
from copy import copy

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate.store import ValueCodec


def test_panorama_geometry_poles_seam_and_area():
    cam = viz.Camera.panorama([1, 2, 3], [0, 1, 0], 6, (9, 5), near="500 pc")
    start, end = cam.rays()
    assert cam.projection == "panorama"
    np.testing.assert_allclose(np.linalg.norm(start - cam.center, axis=1), 0.5)
    np.testing.assert_allclose(np.linalg.norm(end - cam.center, axis=1), 6.5)
    direction = (end - start).reshape(9, 5, 3) / 6
    np.testing.assert_allclose(direction[4, 2], cam.normal, atol=2e-15)
    np.testing.assert_allclose(direction[:, -1] @ cam.vertical, np.cos(np.pi / 10))
    np.testing.assert_allclose(direction[0, 2] @ direction[-1, 2], np.cos(2 * np.pi / 9))
    np.testing.assert_allclose(cam.edges[0].in_units("deg")[[0, -1]], [-180, 180])
    assert cam.solid_angle.shape == cam.resolution
    assert np.all(cam.valid_pixels)
    assert np.asarray(cam.solid_angle.in_units("sr")).sum() == pytest.approx(4 * np.pi)
    assert np.all(cam.solid_angle[:, 2] > cam.solid_angle[:, 0])


def test_panorama_nearly_parallel_north_keeps_orthonormal_axes():
    cam = viz.Camera.panorama([0] * 3, [1, 2, 3], 4, (17, 11), north=[1.000000001, 2.0000000002, 3])
    basis = np.stack([cam.horizontal, cam.vertical, cam.normal])
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(cam.rays()[1], axis=1), 4)


@pytest.mark.parametrize("fov", [45, 180, 260, 360])
@pytest.mark.parametrize("size", [1, 2, 8, (23, 19), (82, 90)])
def test_fisheye_disk_clipped_area_and_distances(size, fov):
    cam = viz.Camera.fisheye([1, 2, 3], [0, 0, 1], "3 kpc", size, fov=fov, near=0.25)
    start, end = cam.rays()
    np.testing.assert_allclose(np.linalg.norm(end - start, axis=1), 3)
    area = np.asarray(cam.metadata()["solid_angle"].in_units("sr"))
    np.testing.assert_allclose(area.sum(), 4 * np.pi * np.sin(np.deg2rad(fov / 4)) ** 2, rtol=2e-14)
    np.testing.assert_array_equal(area > 0, cam.valid_pixels)
    np.testing.assert_allclose(area, area[::-1, ::-1], atol=2e-15)
    valid = cam.valid_pixels.ravel()
    assert np.all(((end[valid] - start[valid]) / 3 @ cam.normal) >= np.cos(np.deg2rad(fov / 2)) - 1e-14)
    nx, ny = cam.resolution
    if nx % 2 and ny % 2:
        np.testing.assert_allclose((end - start)[nx * ny // 2], [0, 0, 3], atol=2e-15)
    if min(nx, ny) >= 8:
        assert not valid[0]
        np.testing.assert_allclose(area[nx // 2, ny // 2], 16 * np.sin(np.deg2rad(fov / 4)) ** 2 / (nx * ny))


@pytest.mark.parametrize("options", [{}, {"fov": "2 rad"}])
def test_batches_tiles_and_recipes(options):
    factory = viz.Camera.fisheye if options else viz.Camera.panorama
    cam = factory([0, 0, 0], [1, -2, 1], 2, (31, 13), near=1, **options)
    codec = ValueCodec(portable_only=True)
    for clone in (
        viz.Camera.from_dict(json.loads(json.dumps(cam.to_dict()))),
        codec.decode(codec.encode(cam)),
        viz.Camera._from_recipe(cam._recipe),
    ):
        np.testing.assert_array_equal(clone.rays(), cam.rays())
        assert clone.projection == cam.projection
        np.testing.assert_array_equal(clone.solid_angle, cam.solid_angle)
    np.testing.assert_array_equal(cam.rays(17, 223)[1], cam.rays()[1][17:223])
    assert cam.rays(3, 3)[0].shape == (0, 3)
    slab = copy(cam)
    object.__setattr__(slab, "edges", (cam.edges[0][2:16], cam.edges[1]))
    np.testing.assert_array_equal(slab.rays(), cam.rays(2 * 13, 15 * 13))
    np.testing.assert_array_equal(slab.solid_angle, cam.solid_angle[2:15])
    np.testing.assert_array_equal(slab.valid_pixels, cam.valid_pixels[2:15])


@pytest.mark.parametrize("bad", [0, -1, 361, [20, 40], np.nan, np.inf, True])
def test_fisheye_invalid_angles(bad):
    with pytest.raises(ValueError):
        viz.Camera.fisheye([0] * 3, [1, 0, 0], 1, 3, fov=bad)


def test_stars_at_seam_pole_and_disk_edge():
    sky = viz.Camera.panorama([0] * 3, [0, 0, 1], 3, (16, 9), near=0.3)
    stars = viz.StellarLayer([[0, 0, -1], [0, 1, 0], [0, 0, 0]], np.eye(3))
    volume = viz.VoronoiVolume([[0, 0, 0]], rho=[0.0])
    image = volume.render(sky, viz.TransferFunction(), stars=stars)
    np.testing.assert_allclose(image.rgb[4, [0, -1], 0], 0.5)
    np.testing.assert_allclose(image.rgb[-1, :, 1].sum(), 1)
    np.testing.assert_allclose(image.rgb.sum(axis=(0, 1)), [1, 1, 0])
    fish = viz.Camera.fisheye([0] * 3, [0, 0, 1], 3, (18, 18))
    stars = viz.StellarLayer([[1, 1, 0], [0, 0, -1], [0, 0, 1]], np.eye(3))
    image = volume.render(fish, viz.TransferFunction(), stars=stars)
    np.testing.assert_allclose(image.rgb.sum(axis=(0, 1)), [1, 0, 1])
    np.testing.assert_array_equal(image.rgb[~fish.valid_pixels.T], 0)


def test_stellar_projection_singularities_use_stable_meridians():
    sky = viz.Camera.panorama([0] * 3, [1, -3, 2], 3, (15, 9))
    fish = viz.Camera.fisheye([0] * 3, [1, -3, 2], 3, (15, 9), fov=360)
    volume = viz.VoronoiVolume([[0, 0, 0]], rho=[0.0])
    for cam, direction, pixel in [(sky, sky.vertical, (-1, 7)), (fish, -fish.normal, (4, -1))]:
        stars = viz.StellarLayer([direction], [[1, 0, 0]])
        image = volume.render(cam, viz.TransferFunction(), stars=stars)
        np.testing.assert_allclose(image.rgb[pixel], [1, 0, 0])


def test_inclusive_fisheye_rim_with_rolled_basis():
    cam = viz.Camera.fisheye([0] * 3, [0, 1, 1], 3, (13, 9), fov=90)
    angle = np.deg2rad([[45], [45.00001]])
    direction = np.sin(angle) * cam.horizontal + np.cos(angle) * cam.normal
    stars = viz.StellarLayer(direction, np.eye(3)[:2])
    volume = viz.VoronoiVolume([[0, 0, 0]], rho=[0.0])
    image = volume.render(cam, viz.TransferFunction(), stars=stars)
    np.testing.assert_allclose(image.rgb.sum(axis=(0, 1)), [1, 0, 0])


@pytest.mark.parametrize(
    "invalid", [{"fov": False}, {"fov": "3 rad"}, {"projection": "panorama"}, {"width": [1, 2]}, {"near": None}]
)
def test_invalid_serialized_lens(invalid):
    settings = viz.Camera.fisheye([0] * 3, [0, 0, 1], 3, 12).to_dict()
    with pytest.raises(ValueError):
        viz.Camera.from_dict({**settings, **invalid})


def test_disk_grid_projection():
    cam = viz.Camera.fisheye([0] * 3, [0, 0, 1], 2, (19, 17))
    gas = viz.grid(SimArray(np.ones((1, 1, 1)), "K"), edges=([-3, 3],) * 3)
    valid = cam.valid_pixels.T
    integral = gas.project(cam).data
    np.testing.assert_allclose(integral[valid], 2)
    assert np.isnan(integral[~valid]).all()
    np.testing.assert_allclose(gas.project(cam, statistic="coverage").data, valid)


def test_unused_fisheye_rays_stay_inside_valid_conservation_domain():
    cam = viz.Camera.fisheye([0] * 3, [0, 0, 1], 1, 12)
    volume = viz.VoronoiVolume([[0, 0, 0], [0, 0, 0.5]], rho=[1, 2]).with_gradients(
        gradients={"rho": np.zeros((2, 3))}, conservative=True, bounds=([-2, -2, -2], [2, 2, 0.99])
    )
    assert np.isfinite(volume.project(cam, field="rho").data[cam.valid_pixels.T]).all()
    ids = viz.mesh_slice(volume, cam, field="rho", depth=1).cell_ids
    np.testing.assert_array_equal(ids >= 0, cam.valid_pixels.T)
    strip = copy(cam)
    object.__setattr__(strip, "edges", (cam.edges[0][:2], cam.edges[1]))
    np.testing.assert_array_equal(strip.rays(), cam.rays(0, 12))
    np.testing.assert_array_equal(strip.rays(0, 1), cam.rays(78, 79))
