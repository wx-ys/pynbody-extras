"""Interpolate physical camera keys and aim at moving targets through the poles."""

import json

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate.store import ValueCodec


def start():
    return viz.Camera((1, 2, 3), (0, 0, 1), (6, 4), 8, (6, 4))


def matrix(cam):
    return np.column_stack((cam.horizontal, cam.vertical, cam.normal))


def test_irregular_time_keys_snap_and_replay():
    a = start()
    b = viz.Camera((3, 0, 5), (1, 0, 0), (4, 2), 6, a.resolution)
    c = viz.Camera((5, -2, 7), (0, 0, -1), (2, 1), 2, a.resolution)
    keys = [(SimArray(np.float32(10), "Myr"), a), ("30 Myr", b), (0.11, c)]
    times = SimArray(np.array([10, 20, 30, 50, 110], dtype="f4"), "Myr")
    path = viz.CameraPath.keyframes(keys, times=times)
    assert len(path) == 5 and path[0] is a and path[2] is b and path[-1] is c
    np.testing.assert_allclose(path[1].center, [2, 1, 4])
    np.testing.assert_allclose(path[1].normal, [np.sqrt(0.5), 0, np.sqrt(0.5)], atol=1e-14)
    np.testing.assert_allclose([2 * e[-1] for e in path[1].edges], [5, 3])
    assert path[1].depth == pytest.approx(7)
    np.testing.assert_allclose(path[3].center, [3.5, -0.5, 5.5])
    assert path[3].depth == pytest.approx(5)
    assert viz.CameraPath.keyframes(keys)[:] == (a, b, c)
    series = viz.VolumeSequence((time, lambda: pytest.fail("camera sampling touched a volume")) for time, _ in keys)
    timeline = series.timeline(path, times=times)
    assert [t.is_snapshot for t in timeline] == [True, False, True, False, True]
    codec = ValueCodec(portable_only=True)
    recovered = codec.decode(json.loads(json.dumps(codec.encode(path))))
    for before, after in zip(path, recovered, strict=True):
        np.testing.assert_array_equal(before.rays(), after.rays())


@pytest.mark.parametrize("easing, t", [("linear", 0.25), ("smooth", 0.15625), ("quadratic_inout", 0.125)])
def test_easing_and_shortest_roll(easing, t):
    a = start()
    b = viz.Camera((5, 2, 3), a.normal, (6, 4), 8, a.resolution, north=(1, 0, 0))
    path = viz.CameraPath.keyframes([(0, a), (4, b)], frames=5, easing=easing)
    np.testing.assert_allclose(path[1].center, [1 + 4 * t, 2, 3])
    np.testing.assert_allclose(path[1].vertical, [np.sin(np.pi * t / 2), np.cos(np.pi * t / 2), 0], atol=1e-14)
    assert path[0] is a and path[-1] is b


def test_short_arc_at_angle_wrap_and_half_turn_with_pole_crossing():
    a = start()
    left = viz.CameraPath.orbit(a, 2, axis=(1, 0, 0), sweep=170, endpoint=True)[-1]
    right = viz.CameraPath.orbit(a, 2, axis=(1, 0, 0), sweep=-170, endpoint=True)[-1]
    mid = viz.CameraPath.keyframes([(1, left), (2, right)], times=[1.5])[0]
    np.testing.assert_allclose(mid.normal, [0, 0, -1], atol=1e-14)
    np.testing.assert_allclose(mid.vertical, [0, -1, 0], atol=1e-14)
    opposite = viz.CameraPath.orbit(a, 2, axis=(1, 0, 0), sweep=180, endpoint=True)[-1]
    path = viz.CameraPath.keyframes([(0, a), (1, opposite)], frames=21)
    for prev, curr in zip(path[:-1], path[1:], strict=True):
        np.testing.assert_allclose(matrix(curr).T @ matrix(curr), np.eye(3), atol=1e-14)
        assert np.linalg.det(matrix(curr)) == pytest.approx(1)
        assert curr.vertical @ prev.vertical == pytest.approx(np.cos(np.pi / 20))
        np.testing.assert_allclose(curr.horizontal, a.horizontal, atol=1e-14)


def test_perspective_interpolates_angles_near_and_depth():
    a = viz.Camera.perspective([0, 0, -4], (0, 0, 1), (10, 50), 7, (6, 4), near=1)
    b = viz.Camera.perspective([0, 0, -10], (0, 0, 1), (110, 70), 11, (6, 4), near=2)
    path = viz.CameraPath.keyframes([(0, a), (2, b)], frames=3)
    expected = viz.Camera.perspective([0, 0, -7], (0, 0, 1), (60, 60), 9, (6, 4), near=1.5)
    assert path[1].projection == "perspective"
    np.testing.assert_allclose(path[1].rays(), expected.rays(), atol=1e-14)


@pytest.mark.parametrize("kind", ["panorama", "fisheye"])
def test_wide_paths_keep_projection_and_replay(kind):
    lens = getattr(viz.Camera, kind)
    a = lens([1, 2, 3], [0, 0, 1], 9, (7, 4), near=1)
    settings = {"fov": 360} if kind == "fisheye" else {}
    b = lens([3, 2, 1], [1, 0, 0], 11, (7, 4), near=3, **settings)
    path = viz.CameraPath.keyframes([(0, a), (2, b)], frames=3)
    mid = path[1]
    assert mid.projection == kind and mid.near == 2 and mid.depth == 10
    np.testing.assert_array_equal(mid.center, [2, 2, 2])
    np.testing.assert_allclose(mid.normal, [np.sqrt(0.5), 0, np.sqrt(0.5)], atol=1e-14)
    if kind == "fisheye":
        assert mid.fov == 270
    turn = viz.CameraPath.orbit(mid, 4)
    codec = ValueCodec(portable_only=True)
    replay = codec.decode(json.loads(json.dumps(codec.encode(turn))))
    for pose, restored in zip(turn, replay, strict=True):
        assert pose.projection == mid.projection and pose.near == 2 and pose.depth == 10
        np.testing.assert_array_equal(pose.center, mid.center)
        np.testing.assert_array_equal(pose.rays(), restored.rays())
        if kind == "fisheye":
            assert pose.fov == mid.fov


def test_fixed_optics_and_pose_do_not_drift():
    for camera in (
        viz.Camera.perspective([11, 3, 5], [1, 2, 3], (37, 63), 11, 4, near=3),
        viz.Camera.fisheye([11, 3, 5], [1, 2, 3], 11, 4, near=3, fov=360),
    ):
        end = viz.Camera.from_dict({**camera.to_dict(), "center": (12, 3, 5)})
        path = viz.CameraPath.keyframes([(0, camera), (300, end)], times=[8, 34, 43, 54])
        for pose in path:
            assert pose.depth == camera.depth and pose.near == camera.near
            np.testing.assert_array_equal(pose.center[1:], camera.center[1:])
            np.testing.assert_array_equal(pose.edges, camera.edges)
            np.testing.assert_array_equal(matrix(pose), matrix(camera))


def test_target_path_uses_positions_not_just_viewing_angles():
    observers = SimArray([[0, 0, 0], [1000, 0, 0]], "pc")
    targets = np.array([[0, 0, 1], [1, 3, 0]])
    keys = viz.CameraPath.look_at(start(), observers, targets)
    path = viz.CameraPath.keyframes(enumerate(keys), targets=targets, frames=5)
    assert path[0] is keys[0] and path[-1] is keys[1]
    np.testing.assert_allclose(path[2].normal, [0, 3 / np.sqrt(10), 1 / np.sqrt(10)], atol=1e-14)
    for cam in path:
        np.testing.assert_allclose(cam.horizontal, [1, 0, 0], atol=1e-14)
    aim = viz.CameraPath.look_at(start(), [0, 0, 0], [[0, 1, 0.01], [0, 1, 0], [0, 1, -0.01]])
    for cam in aim:
        assert cam.vertical[2] < -0.999
    steady = viz.CameraPath.look_at(start(), [[0, 0, -1], [0, 0, 2]], [0, 0, 0])
    np.testing.assert_allclose(steady[0].vertical, steady[1].vertical)


def test_tiny_resolved_time_interval_keeps_midpoint():
    a = start()
    b = viz.Camera((5, 2, 3), a.normal, 4, 8, a.resolution)
    path = viz.CameraPath.keyframes([(1e16, a), (1e16 + 4, b)], times=[1e16 + 2])
    np.testing.assert_allclose(path[0].center, [3, 2, 3])
    assert viz.CameraPath.keyframes([(1.0, a)], times=["1000 Myr"])[0] is a


@pytest.mark.parametrize("outside", [10**16 - 2, 10**16 + 6])
def test_tiny_time_interval_does_not_snap_an_outside_sample(outside):
    a = start()
    epochs = [10**16, 10**16 + 4]
    series = viz.VolumeSequence.from_times(epochs, [lambda: None, lambda: None])
    with pytest.raises(ValueError, match="interval"):
        viz.CameraPath.keyframes([a, a], key_times=epochs, times=[outside])
    with pytest.raises(ValueError, match="interval"):
        series.timeline(a, times=[outside])
    # Ordinary endpoint conversion noise should still snap to the keys.
    path = viz.CameraPath.keyframes([(1, a), (2, a)], times=[np.nextafter(1.0, 0.0), np.nextafter(2.0, 3.0)])
    assert path[:] == (a, a)


@pytest.mark.parametrize(
    "samples",
    [
        [2**53 + 1],
        [np.uint64(2**53 + 1)],
        [np.array(2**53 + 1)],
        [SimArray(2**53 + 1, "Gyr")],
        SimArray(np.array([2**53 + 1], dtype=np.uint64), "Gyr"),
    ],
)
def test_unresolved_integer_midpoint_is_never_a_measurement(samples):
    a = start()
    epochs = [2**53, 2**53 + 2]
    series = viz.VolumeSequence.from_times(epochs, [lambda: None, lambda: None])
    with pytest.raises(ValueError, match="time"):
        viz.CameraPath.keyframes([a, a], key_times=epochs, times=samples)
    with pytest.raises(ValueError, match="time"):
        series.timeline(a, times=samples)


def test_frame_count_must_fit_a_python_sequence():
    a = start()
    series = viz.VolumeSequence.from_times([1, 2], [lambda: None, lambda: None])
    with pytest.raises(ValueError, match="dissolve_frames"):
        series.timeline(a, dissolve_frames=np.uint64(2**64 - 1))


def test_unit_bearing_key_time_vector_is_converted_before_iteration():
    a = start()
    b = viz.Camera((5, 2, 3), a.normal, 4, 8, a.resolution)
    epochs = SimArray(np.array([10, 30], dtype="f4"), "Myr")
    path = viz.CameraPath.keyframes([a, b], key_times=epochs, times=[0.01, 0.02, 0.03])
    assert path[0] is a and path[-1] is b
    np.testing.assert_allclose(path[1].center, [3, 2, 3])
    with pytest.raises(ValueError):
        viz.CameraPath.keyframes([a], key_times=epochs)
    with pytest.raises(ValueError):
        viz.CameraPath.keyframes([a, b], key_times=np.ma.array([1, 2]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"times": [0, 0.5, 0.4]},
        {"times": [np.nan]},
        {"times": []},
        {"times": [2.1]},
        {"times": np.ma.array([1.0])},
        {"frames": 3, "times": [0, 1]},
        {"frames": True},
        {"frames": np.timedelta64(2, "s")},
        {"frames": 1},
        {"easing": "unknown"},
        {"targets": [[1, 2, 3], [1, 2, 3]]},
        {"targets": [[1, 3, 3], [1, 2, 4]]},
    ],
)
def test_bad_key_settings(kwargs):
    with pytest.raises(ValueError):
        viz.CameraPath.keyframes([(0, start()), (2, start())], **kwargs)


def test_bad_keys_and_invalid_aim():
    a = start()
    p = viz.Camera.perspective(a.center, a.normal, 90, a.depth, a.resolution)
    b = viz.Camera(a.center, a.normal, 1, a.depth, 2)
    for keys in ([], [(0, a), (0, a)], [(0, a), (-1, a)], [(0, a), (1, p)], [(0, a), (1, b)]):
        with pytest.raises(ValueError):
            viz.CameraPath.keyframes(keys, frames=3)
    with pytest.raises(TypeError):
        viz.CameraPath.keyframes([(0, None)])
    with pytest.raises(ValueError):
        viz.CameraPath.look_at(a, [[0, 0, 0]], [[0, 0, 0]])
    with pytest.raises(ValueError):
        viz.CameraPath.look_at(a, [0, 0, 0], np.ma.array([0, 0, 1]))
    with pytest.raises(ValueError):
        viz.CameraPath.look_at(a, np.ones((3, 3)), np.zeros((2, 3)))
