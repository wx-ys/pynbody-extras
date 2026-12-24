"""Interpolate display particles in the same physical frame as the endpoint measurements."""

import json

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit, UnitsException

from pynbodyext import viz
from pynbodyext.properties import ParticleSample


def source(ids, x):
    return {"iord": ids, "pos": np.column_stack((x, np.zeros((len(ids), 2))))}


def test_physical_time_exact_ids_units_and_periods():
    high = 2**64 - 1
    left = source([high, 4, high - 1, 13], [9, 2, 1, 7])
    left["mass"] = SimArray([2, 4, 6, 7], "Msol")
    right = source(np.array([high - 1, high, 5, 4], dtype=np.uint64), [9, 1, 2, 6])
    right["pos"] = SimArray(right["pos"] * 1000, "pc")
    right["mass"] = SimArray([8, 4, 3, 2], "Msol").in_units("kg")
    track = viz.ParticleMotion([("500 Myr", left), (2.5, right)], boxsize=["10 kpc", 12, 15], fields={"mass": "Msol"})
    first, quarter, middle, last = track.frames(SimArray([500, 1000, 1500, 2500], "Myr"))
    assert first["iord"].tolist() == left["iord"]
    assert last["iord"].tolist() == right["iord"].tolist()
    assert quarter["iord"].tolist() == [high, 4, high - 1]
    np.testing.assert_allclose(quarter["pos"].in_units("pc")[:, 0], [9500, 3000, 500])
    np.testing.assert_allclose(quarter["mass"].in_units("Msol"), [2.5, 3.5, 6.5])
    np.testing.assert_allclose(middle["pos"][:, 0], [0, 4, 0], atol=1e-14)
    np.testing.assert_array_equal(track.at("2.5 Gyr")["pos"][:, 0], [9, 1, 2, 6])
    first["pos"][:] = -1
    quarter["mass"][:] = -2
    np.testing.assert_array_equal(left["pos"][:, 0], [9, 2, 1, 7])
    np.testing.assert_array_equal(left["mass"], [2, 4, 6, 7])


def test_hermite_endpoint_derivatives_and_nonuniform_time():
    # x(t) = t^3 - 2 t. Velocities are derivatives in kpc / Gyr.
    def epoch(t):
        row = source([1], [t**3 - 2 * t])
        row["vel"] = SimArray([[3.0 * t**2 - 2, 0, 0]], "kpc Gyr^-1").in_units("km s^-1")
        return row

    series = [(t, epoch(t)) for t in (0, 2, 2.5)]
    track = viz.ParticleMotion(series, method="hermite")
    for time in [0, 0.5, 1, 1.9999, 2, 2.0001, 2.25, 2.5]:
        assert track.at(time)["pos"][0, 0] == pytest.approx(time**3 - 2 * time, abs=1e-12)
    assert viz.ParticleMotion(series).at(1)["pos"][0, 0] == pytest.approx(2)
    bare = dict(source([1], [0]), vel=[[1, 0, 0]])
    still = dict(source([1], [0]), vel=[[0, 0, 0]])
    x = viz.ParticleMotion([(0, bare), (1, still)], method="hermite").at(0.5)["pos"][0, 0]
    assert x == pytest.approx(Unit("km s^-1").ratio("kpc Gyr^-1") / 8)


def test_live_and_detached_frames_use_their_own_context_and_presence_mask():
    def live(scale):
        snap = pynbody.new(dm=2)
        snap.properties.update(a=scale, h=0.5)
        snap["iord"] = np.array([42, 2**63 + 3], dtype=np.uint64)
        snap["pos"] = SimArray([[2.0, 0, 0], [4.0, 0, 0]], "kpc a h^-1")
        snap["vel"] = SimArray(np.zeros((2, 3)), "km s^-1")
        snap["mass"] = SimArray([5.0, 6.0], "Msol h^-1")
        return snap.dm

    fields = {"mass": "Msol"}
    sample = ParticleSample([99, 42], fields=fields)(live(0.75))
    motion = viz.ParticleMotion([(0, live(0.25)), (2, sample)], fields=fields)
    assert motion.at(2)["iord"].tolist() == [42]
    mid = motion.at(1)
    np.testing.assert_allclose(mid["pos"], [[2, 0, 0]])
    np.testing.assert_allclose(mid["mass"], [10])


def test_missing_particles_do_not_move_through_a_gap():
    series = [(0, source([1], [1])), (1, source([], [])), (3, source([1], [9]))]
    motion = viz.ParticleMotion(series)
    for row in motion.frames([0.5, 1, 1.5]):
        assert row["pos"].shape == (0, 3) and row["iord"].shape == (0,)


def test_custom_ids_do_not_round_at_the_signed_unsigned_boundary():
    high = 2**63 - 1
    a = {"tracer": np.array([-1, high - 1, high], dtype=np.int64), "pos": np.zeros((3, 3))}
    b = {"tracer": np.array([high, high + 1], dtype=np.uint64), "pos": np.full((2, 3), 2)}
    row = viz.ParticleMotion([(0, a), (1, b)], missing="fade", id_field="tracer").at(0.25)
    assert row["iord"].tolist() == [high, -1, high - 1, high + 1]
    np.testing.assert_allclose(row["motion_weight"], [1, 0.75, 0.75, 0.25])
    np.testing.assert_allclose(row["pos"][:, 0], [0.5, 0, 0, 2])


def test_periodic_hermite_wraps_with_shortest_steps_and_explicit_tie():
    velocity = SimArray([[2, 0, 0], [-5, 0, 0]], "kpc Gyr^-1")
    a = dict(source([1, 2], [-1, 2]), vel=velocity)
    b = dict(source([1, 2], [11, 7]), vel=velocity)
    motion = viz.ParticleMotion([(0, a), (1, b)], boxsize=10, method="hermite")
    np.testing.assert_allclose(motion.at(0.25)["pos"][:, 0], [9.5, 0.75])
    np.testing.assert_allclose(motion.at(0.75)["pos"][:, 0], [0.5, 8.25])


def test_periodic_half_step_decides_direction_before_rounding():
    below, above = np.nextafter(0.5, 0), np.nextafter(0.5, 1)
    ids = list(range(6))
    start = source(ids, np.zeros(6))
    end = source(ids, [below, 0.5, above, -below, -0.5, -above])
    track = viz.ParticleMotion([(0, start), (1, end)], boxsize=1)
    np.testing.assert_allclose(track.at(0.5)["pos"][:, 0], [0.25, 0.75, 0.75, 0.75, 0.75, 0.25])


def test_input_family_and_id_namespace_are_checked():
    sim = pynbody.new(dm=1, star=1)
    sim["iord"] = np.array([7, 7], dtype=np.uint64)
    sim["pos"] = SimArray(np.zeros((2, 3)), "kpc")
    sim["vel"] = SimArray(np.zeros((2, 3)), "km s^-1")
    with pytest.raises(ValueError, match="family"):
        viz.ParticleMotion([(0, sim)]).at(0)
    with pytest.raises(ValueError, match="family"):
        viz.ParticleMotion([(0, sim.star), (1, sim.dm)]).at(0.5)
    sample = ParticleSample([7])(sim.star)
    with pytest.raises(ValueError, match="id_field"):
        viz.ParticleMotion([(0, sample)], id_field="tracer").at(0)


def test_exact_frames_preserve_family_across_unlabelled_sources():
    sim = pynbody.new(dm=1, star=1)
    sim["iord"] = np.array([7, 7], dtype=np.uint64)
    sim["pos"] = SimArray(np.zeros((2, 3)), "kpc")
    track = viz.ParticleMotion([(0, sim.star), (1, source([7], [1])), (2, lambda: sim.dm)])
    frames = track.frames([0, 1, 2])
    assert next(frames)["iord"].tolist() == [7]
    assert next(frames)["iord"].tolist() == [7]
    with pytest.raises(ValueError, match="family"):
        next(frames)


def test_fading_only_changes_display_weight_and_motion_has_one_central_peak():
    left = dict(source([4, 5], [-2, -3]), mass=[1, 2])
    right = dict(source([7, 4], [3, 2]), mass=[6, 3])
    rows = [(0, left), (1, right)]
    fields = {"mass": "Msol"}
    cam = viz.Camera([0, 0, 0], [0, 0, 1], (7, 1), 2, (7, 1))
    state = viz.ParticleMotion(rows, fields=fields).at(0.5)
    image = viz.particles(state, color=(1, 0, 0)).linear(cam)
    np.testing.assert_array_equal(image[0, :, 0], [0, 0, 0, 2, 0, 0, 0])
    fade = viz.ParticleMotion(rows, fields=fields, missing="fade").at(0.25)
    np.testing.assert_array_equal(fade["iord"], [4, 5, 7])
    np.testing.assert_allclose(fade["mass"], [1.5, 2, 6])
    np.testing.assert_allclose(fade["motion_weight"], [1, 0.75, 0.25])
    image = viz.particles(fade, color=(1, 0, 0), weight="motion_weight").linear(cam)
    np.testing.assert_allclose(image[0, :, 0], [1.5, 0, 1.5, 0, 0, 0, 1.5])


def test_loaders_are_lazy_and_each_bracket_is_prepared_once():
    loads = []

    def load(time):
        loads.append(time)
        return source([1], [time])

    track = viz.ParticleMotion((k, lambda k=k: load(k)) for k in range(7))
    assert not loads
    frames = track.frames([0.25, 0.5, 1.0, 1.75, 6.0])
    first = next(frames)
    assert loads == [0, 1]
    first["pos"][:] = 200
    assert [float(row["pos"][0, 0]) for row in frames] == pytest.approx([0.5, 1, 1.75, 6])
    assert loads == [0, 1, 2, 6]


@pytest.mark.parametrize("times", [[-0.01], [2.1], [0, 0], [1, 0], [np.nan], np.ma.array([1.0])])
def test_bad_schedule_never_loads_sources(times):
    track = viz.ParticleMotion((t, lambda: pytest.fail("loaded")) for t in (0, 2))
    with pytest.raises(ValueError):
        list(track.frames(times))


def test_bad_identity_geometry_and_units():
    good = source([1], [0])
    for row in (
        source([1, 1], [0, 1]),
        source([1.0], [0]),
        source([True], [0]),
        source([1], [np.nan]),
        dict(good, pos=np.ma.masked_all((1, 3))),
        dict(good, pos=[[1, 2]]),
        dict(good, pos=SimArray([[0, 0, 0]], "K")),
    ):
        with pytest.raises((ValueError, UnitsException)):
            viz.ParticleMotion([(0, good), (1, row)]).at(0.5)
    for options in ({"method": "orbit"}, {"missing": "guess"}, {"boxsize": [1, 2, 0]}, {"fields": {"pos": "kpc"}}):
        with pytest.raises(ValueError):
            viz.ParticleMotion([(1, good)], **options)
    with pytest.raises((KeyError, ValueError), match="vel"):
        viz.ParticleMotion([(0, good), (1, good)], method="hermite").at(0.5)
    with pytest.raises(ValueError, match="time"):
        viz.ParticleMotion([(1, good), (1, good)])


def test_complete_cubemap_in_rolled_camera_basis():
    cam = viz.Camera.panorama([1, 2, 3], [1, -1, 3], 7, (42, 21), north=[2, 1, 1], near=0.5)
    faces = viz.cubemap(cam, resolution=9)
    assert list(faces) == ["front", "right", "back", "left", "top", "bottom"]
    assert sum(np.asarray(c.solid_angle).sum() for c in faces.values()) == pytest.approx(4 * np.pi)
    n, h, v = cam.normal, cam.horizontal, cam.vertical
    for face, direction in zip(faces.values(), (n, h, -n, -h, v, -v), strict=True):
        assert face.projection == "perspective" and face.resolution == (9, 9)
        assert face.near == cam.near and face.depth == cam.depth
        np.testing.assert_array_equal(face.center, cam.center)
        np.testing.assert_allclose(face.normal, direction, atol=1e-15)
        # Camera uses object identity. The portable contract is equality of every ray.
        np.testing.assert_array_equal(viz.Camera.from_dict(face.to_dict()).rays(), face.rays())
    np.testing.assert_allclose(faces["right"].horizontal, -n, atol=1e-15)
    np.testing.assert_allclose(faces["top"].vertical, -n, atol=1e-15)
    np.testing.assert_allclose(faces["bottom"].vertical, n, atol=1e-15)


def test_parallel_stereo_preserves_pose_and_radial_depth():
    cam = viz.Camera.perspective([4, -1, 2], [0, 4, 1], (84, 71), 2, (9, 7), near=1, north=[1, 1, 1])
    left, right = viz.stereo(cam, baseline="250 pc")
    np.testing.assert_allclose((left.center + right.center) / 2, cam.center)
    np.testing.assert_allclose(right.center - left.center, 0.25 * cam.horizontal)
    for a, b in zip(left.rays(), right.rays(), strict=True):
        np.testing.assert_allclose(b - a, np.broadcast_to(0.25 * cam.horizontal, a.shape))
    assert viz.stereo(cam, baseline=0) == (cam, cam)
    ortho = viz.Camera([0, 0, 0], [0, 0, 1], 2, 3, 8)
    with pytest.raises(ValueError):
        viz.stereo(ortho, baseline=1)
    with pytest.raises(ValueError):
        viz.cubemap(ortho, resolution=8)
    for bad in (-1, True, np.nan):
        with pytest.raises(ValueError):
            viz.stereo(cam, baseline=bad)
        with pytest.raises(ValueError):
            viz.cubemap(cam, resolution=bad)


def test_stereo_checks_resolved_displacement_relative_to_the_baseline():
    cam = viz.Camera.perspective((1e6, 0, 0), (0, 0, 1), 30, 1, 8)
    with pytest.raises(ValueError, match="baseline"):
        viz.stereo(cam, baseline=1.2e-10)
    # One axis can lose the whole offset while the two observers remain distinct.
    rolled = viz.Camera.perspective((1e6, 0, 0), (0, 0, 1), 30, 1, 8, north=(1, 1, 0))
    with pytest.raises(ValueError, match="baseline"):
        viz.stereo(rolled, baseline=1.2e-10)
    for pose, distance in [(rolled, 1e-7), (viz.Camera.perspective((0, 0, 0), (0, 0, 1), 30, 1, 8), 1.2e-10)]:
        left, right = viz.stereo(pose, baseline=distance)
        np.testing.assert_allclose((right.center - left.center) / distance, pose.horizontal, atol=0.002)


def test_frame_export_resumes_only_verified_frames_and_validates_before_render(tmp_path):
    root = tmp_path / "view"
    cam = viz.Camera([0, 0, 0], [0, 0, 1], 4, 3, 7)
    path = viz.CameraPath.orbit(cam, 3)
    recipe = {"source": "sample-v1", "stretch": 2}
    calls = []

    def render(key):
        calls.append(key)
        if len(calls) == 2:
            raise RuntimeError("interruption")
        return np.full((7, 7, 3), path.index(key), dtype=np.float32)

    with pytest.raises(RuntimeError, match="interruption"):
        viz.write_frames(root, path, recipe=recipe, render=render)
    assert len(list(root.glob("*.npy"))) == 1
    with pytest.raises(FileExistsError):
        viz.write_frames(root, path, recipe=recipe, render=render)
    for frames, config in (
        (path, dict(recipe, source="sample-v2")),
        (path, dict(recipe, stretch=3)),
        (path[:2], recipe),
    ):
        with pytest.raises(ValueError, match="match"):
            viz.write_frames(root, frames, recipe=config, render=render, resume=True)
    assert len(calls) == 2
    files = viz.write_frames(root, path, recipe=recipe, render=render, resume=True)
    assert calls[2:] == list(path[1:])
    for i, item in enumerate(files):
        np.testing.assert_array_equal(np.load(item, allow_pickle=False), i)
    files[0].write_bytes(b"damaged")
    files[1].unlink()
    viz.write_frames(root, path, recipe=recipe, render=render, resume=True)
    assert calls[4:] == list(path[:2])


def test_frame_export_records_explicit_physical_times_and_only_writes_numeric_images(tmp_path):
    cam = viz.Camera.perspective([0, 0, 0], [0, 0, 1], 90, 3, 7)
    series = viz.VolumeSequence([(0, lambda: None), (1.0, lambda: None)])
    timeline = series.timeline(cam, times=["500 Myr"])
    recipe = {"source": "example-1"}
    root = tmp_path / "view"
    with pytest.raises(ValueError):
        viz.write_frames(root, timeline, recipe=recipe, render=lambda key: np.array([[key]], object))
    assert not list(root.glob("*.npy"))
    paths = viz.write_frames(root, timeline, recipe=recipe, render=lambda key: np.zeros((7, 7)), resume=True)
    assert len(paths) == 1
    manifest = json.loads((root / "frames.json").read_text(encoding="utf-8"))
    assert manifest["frames"][0]["time_gyr"] == pytest.approx(0.5)
    assert manifest["frames"][0]["source_indices"] == [0, 1]
    np.testing.assert_array_equal(viz.Camera.from_dict(manifest["frames"][0]["camera"]).rays(), cam.rays())
