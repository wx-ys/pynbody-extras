"""Rigid camera orbits and incremental rendering with an unchanged display geometry."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import VolumeData
from pynbodyext.imaging.volume import Camera, CameraPath, TransferFunction, VoronoiVolume


def _view():
    return Camera([1, 2, 0], [0, 0, 1], (3, 2), 4, (3, 2))


def test_full_orbit_has_no_duplicate_and_carries_north_through_poles():
    initial = _view()
    path = CameraPath.orbit(initial, frames=np.int64(4), axis=[1e290, 0, 0])
    assert len(path) == 4 and path[0] is initial
    np.testing.assert_allclose([c.normal for c in path], [[0, 0, 1], [0, -1, 0], [0, 0, -1], [0, 1, 0]], atol=1e-15)
    np.testing.assert_allclose([c.vertical for c in path], [[0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1]], atol=1e-15)
    for camera in path:
        np.testing.assert_allclose(camera.horizontal, initial.horizontal)
        np.testing.assert_array_equal(camera.center, initial.center)
        assert camera.depth == initial.depth
        assert camera.resolution == (3, 2)
        for actual, expected in zip(camera.edges, initial.edges, strict=True):
            np.testing.assert_array_equal(actual, expected)
            assert actual.units == expected.units


def test_perspective_orbit_rotates_all_rays_about_radial_midpoint():
    initial = Camera.perspective([1, 2, -5], [0, 0, 1], (38, 56), 8, (5, 7), near="1000 pc")
    path = CameraPath.orbit(initial, frames=4, axis=[0, 1, 0])
    turn = path[1]
    np.testing.assert_allclose(turn.center, [-4, 2, 0], atol=1e-14)
    assert turn.near == initial.near and turn.depth == initial.depth
    assert turn.projection == "perspective"
    for before, after in zip(initial.rays(), turn.rays(), strict=True):
        np.testing.assert_allclose(
            after, np.column_stack((before[:, 2] + 1, before[:, 1], 1 - before[:, 0])), atol=1e-14
        )
    np.testing.assert_allclose(turn.metadata()["solid_angle"], initial.metadata()["solid_angle"])


def test_partial_reverse_sweep_and_explicit_pivot_in_physical_units():
    initial = _view()
    pivot = [0, "1000 pc", SimArray(0.0, "kpc")]
    path = CameraPath.orbit(initial, frames=3, pivot=pivot, sweep="-90 deg", endpoint=True)
    np.testing.assert_allclose(path[-1].center, [1, 0, 0], atol=1e-15)
    np.testing.assert_allclose(path[-1].horizontal, [0, -1, 0], atol=1e-15)
    np.testing.assert_allclose(path[1].center, [np.sqrt(2), 1, 0], atol=1e-15)
    assert CameraPath.orbit(initial, frames=1, endpoint=True)[0] is initial


def test_rotating_about_a_line_preserves_the_axial_coordinate():
    camera = Camera([1, 2, 3], [1, 0, 0], 2, 1, 1)
    angle = SimArray(np.pi / 2, "rad")
    path = CameraPath.orbit(camera, 2, pivot=[0, 0, 1e20], sweep=angle, endpoint=True)
    np.testing.assert_allclose(path[1].center, [-2, 1, 3], atol=1e-14)


def test_custom_path_streams_exactly_one_scene_call_per_requested_frame():
    cameras = [_view(), _view()]
    path = CameraPath(cameras)
    cameras.clear()
    assert len(path) == 2
    assert path[:] == (path[0], path[1])
    seen = []
    calls = []

    def transfer(camera):
        seen.append(camera)
        return TransferFunction().constant(color="red", strength=len(seen))

    class Scene:
        def render(self, camera, transfer, *, batch_size):
            calls.append((camera, batch_size))
            return volume.render(camera, transfer, batch_size=batch_size)

    volume = VolumeData(axes=("x", "y", "z"), edges=([-1, 3], [0, 4], [-2, 2]))
    frames = path.render(Scene(), transfer, batch_size=3)
    assert seen == calls == []
    first = next(frames)
    assert seen == [path[0]] and calls == [(path[0], 3)]
    assert first.camera is path[0] and first.rgb.shape == (2, 3, 3)
    np.testing.assert_allclose(first.rgb[..., 0], 4)
    second = next(frames)
    np.testing.assert_allclose(second.rgb[..., 0], 8)
    assert calls == [(path[0], 3), (path[1], 3)]
    with pytest.raises(StopIteration):
        next(frames)
    fixed = TransferFunction().constant(color="blue")
    for camera, frame in zip(path, path.render(volume, fixed), strict=True):
        np.testing.assert_array_equal(frame.rgb, volume.render(camera, fixed).rgb)


def test_orbit_agrees_for_two_sites_and_two_cartesian_slabs():
    # The sites share a single face at z=0. Every finite ray lies inside
    # the grid, so both representations describe the same field.
    rho = SimArray([1.0, 3.0], "Msol kpc^-3")
    grid = VolumeData(axes=("x", "y", "z"), edges=([-4, 6], [-3, 7], [-5, 0, 5]), rho=rho[None, None, :])
    sites = VoronoiVolume([[1, 2, -1], [1, 2, 1]], rho=rho)
    transfer = (
        TransferFunction()
        .tophat("rho", lower=0, upper=2, color="red")
        .tophat("rho", lower=2, upper=4, color="blue")
        .opacity("rho", reference="1 Msol kpc^-3", strength=0.2)
    )
    path = CameraPath.orbit(_view(), frames=8, axis=(1, 0, 0))
    for a, b in zip(path.render(grid, transfer), path.render(sites, transfer, batch_size=2), strict=True):
        np.testing.assert_allclose(a.rgb, b.rgb, atol=1e-14)
        np.testing.assert_allclose(a.coverage, b.coverage, atol=1e-14)
        np.testing.assert_allclose(a.transmittance, b.transmittance, atol=1e-14)


@pytest.mark.parametrize(
    "options",
    [
        {"frames": 0},
        {"frames": -1},
        {"frames": 1.5},
        {"frames": True},
        {"axis": [0, 0, 0]},
        {"axis": [1, np.inf, 1]},
        {"axis": np.ma.array([1, 0, 0], mask=True)},
        {"pivot": [1, 2]},
        {"pivot": [0, np.nan, 1]},
        {"pivot": np.ma.array([1, 2, 3], mask=True)},
        {"sweep": np.inf},
        {"sweep": np.ma.masked},
        {"endpoint": "yes"},
    ],
)
def test_invalid_orbit_parameters(options):
    with pytest.raises(ValueError):
        CameraPath.orbit(_view(), **({"frames": 2} | options))


def test_invalid_path_or_stream_parameters():
    with pytest.raises(TypeError, match="Camera"):
        CameraPath([_view(), None])
    with pytest.raises(ValueError, match="empty"):
        CameraPath([])
    with pytest.raises(ValueError, match="resolution"):
        CameraPath([_view(), Camera([0, 0, 0], [1, 0, 0], 1, 1, (2, 3))])
    path = CameraPath([_view()])
    with pytest.raises(ValueError, match="batch_size"):
        next(path.render(VolumeData(), TransferFunction(), batch_size=0))
    with pytest.raises(TypeError, match="TransferFunction"):
        next(path.render(VolumeData(), lambda camera: None))
