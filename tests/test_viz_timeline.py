"""Synchronize camera poses with physical snapshot times and compare linear renders."""

import weakref

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate.store import ValueCodec


def origin():
    return viz.Camera((0, 0, 0), (0, 0, 1), (3, 2), 2, (3, 2))


def path(count):
    return viz.CameraPath.orbit(origin(), count, axis=(0, 1, 0), sweep=180, endpoint=True)


def scene(i):
    # Distinct near and far halves make an image taken from the wrong pose visible.
    rho = [1 + i, 6 + i]
    if i == 1:
        return viz.scene(viz.VoronoiData.from_fields([[0, 0, -1], [0, 0, 1]], rho=rho))
    return viz.scene({"rho": np.array(rho).reshape(1, 1, 2)}, edges=([-2, 2], [-2, 2], [-2, 0, 2]))


def transfer():
    return (
        viz.TransferFunction()
        .tophat("rho", color="red", lower=0, upper=5)
        .constant(color="blue", weight_field="rho", reference=1)
        .opacity("rho", reference=2)
    )


def test_schedule_is_replayable_and_independent_of_snapshot_io():
    from pynbodyext.imaging.volume import CameraSample, CameraTimeline

    assert viz.CameraSample is CameraSample and viz.CameraTimeline is CameraTimeline
    series = viz.VolumeSequence((t, lambda: pytest.fail("loaded a scene")) for t in ("10 Myr", 0.03, 0.11))
    cameras = path(5)
    times = SimArray([10, 15, 30, 70, 110], "Myr")
    timeline = series.timeline(cameras, times=times)
    assert isinstance(timeline, CameraTimeline)
    assert len(timeline) == 5
    times[:] = 999
    timeline.times[:] = 333
    for _ in range(2):
        samples = list(timeline)
        assert all(isinstance(s, CameraSample) for s in samples)
        assert [s.camera for s in samples] == list(cameras)
        np.testing.assert_allclose(timeline.times.in_units("Myr"), [10, 15, 30, 70, 110])
        np.testing.assert_allclose([s.time.in_units("Myr") for s in samples], [10, 15, 30, 70, 110])
        assert [s.is_snapshot for s in samples] == [True, False, True, False, True]
        assert [s.source_indices for s in samples] == [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]
        assert [s.fraction for s in samples] == pytest.approx([0, 0.25, 0, 0.5, 0])


def test_convert_unit_bearing_samples_at_double_precision():
    sources = [scene(0), scene(1)]
    series = viz.VolumeSequence.from_times([0.01, 0.03], sources)
    times = SimArray(np.array([10, 30], dtype="f4"), "Myr")
    assert all(sample.is_snapshot for sample in series.timeline(origin(), times=times))
    scalar_times = [SimArray(np.float32(t), "Myr") for t in (10, 30)]
    assert all(sample.is_snapshot for sample in series.timeline(origin(), times=scalar_times))
    from_single = viz.VolumeSequence.from_times(times, sources)
    assert all(sample.is_snapshot for sample in from_single.timeline(origin(), times=series.times))


def test_snap_tolerance_never_collapses_a_resolvable_midpoint():
    series = viz.VolumeSequence.from_times([1e16, 1e16 + 4], [scene(0), scene(1)])
    (sample,) = series.timeline(origin(), times=[1e16 + 2])
    assert sample.fraction == 0.5
    assert not sample.is_snapshot


def test_moving_dissolve_renders_both_sources_through_the_same_pose():
    scenes = [scene(i) for i in range(3)]
    series = viz.VolumeSequence.from_times([0, 1, 4], scenes)
    cameras = path(5)
    tf = transfer()
    frames = list(series.render(cameras, tf, dissolve_frames=5, batch_size=2))
    assert len(frames) == 5
    for i, frame in enumerate(frames):
        assert isinstance(frame, viz.EvolutionFrame)
        assert frame.camera is cameras[i] and float(frame.time) == pytest.approx(i)
        left, right = frame.source_indices
        assert (left, right) == [(0, 0), (1, 1), (1, 2), (1, 2), (2, 2)][i]
        fraction = [0, 0, 1 / 3, 2 / 3, 0][i]
        assert frame.fraction == pytest.approx(fraction)
        a = scenes[left].render(cameras[i], tf)
        b = scenes[right].render(cameras[i], tf)
        for name in ("rgb", "coverage", "transmittance"):
            expected = (1 - fraction) * getattr(a, name) + fraction * getattr(b, name)
            np.testing.assert_allclose(getattr(frame, name), expected)
    codec = ValueCodec(portable_only=True)
    restored = codec.decode(codec.encode(frames[2]))
    assert restored.camera.to_dict() == cameras[2].to_dict()
    assert restored.time == frames[2].time and restored.source_indices == (1, 2)
    assert not restored.is_snapshot
    np.testing.assert_array_equal(restored.rgb, frames[2].rgb)


def test_snapshot_poses_and_nonuniform_fixed_camera_match_direct_measurements():
    scenes = [scene(i) for i in range(3)]
    series = viz.VolumeSequence.from_times([0, 0.7, 2], scenes)
    cameras = path(3)
    tf = transfer()
    for i, frame in zip(range(len(cameras)), series.timeline(cameras).render(tf), strict=True):
        assert frame.camera is cameras[i] and frame.is_snapshot
        assert frame.time == series.times[i]
        np.testing.assert_array_equal(frame.rgb, scenes[i].render(cameras[i], tf).rgb)
    camera = cameras[0]
    times = ["350 Myr", "700 Myr", "1 Gyr"]
    fixed = list(series.render(camera, tf, times=times))
    assert [f.camera for f in fixed] == [camera] * 3
    assert [f.fraction for f in fixed] == pytest.approx([0.5, 0, 0.3 / 1.3])
    assert fixed[1].source_indices == (1, 1)
    np.testing.assert_array_equal(fixed[1].rgb, scenes[1].render(camera, tf).rgb)


def test_loader_lifetimes_and_per_sample_transfer():
    loaded, refs, requests, calls = [], [], [], []

    class Scene:
        def __init__(self, i):
            self.i = i

        def render(self, camera, tf, *, batch_size):
            calls.append((self.i, camera, tf, batch_size))
            return scene(self.i).render(camera, tf)

    def load(i):
        loaded.append(i)
        current = Scene(i)
        refs.append(weakref.ref(current))
        assert sum(r() is not None for r in refs) <= 2
        return current

    def choose(sample):
        current = viz.TransferFunction().constant(color="red", strength=1 + float(sample.time))
        requests.append((sample.camera, current))
        return current

    cameras = path(5)
    series = viz.VolumeSequence((i, lambda i=i: load(i)) for i in range(5))
    movie = series.timeline(cameras, times=[0, 0.25, 0.5, 1.5, 4])
    frames = movie.render(choose, batch_size=3)
    assert loaded == requests == calls == []
    for i, frame in enumerate(frames):
        assert len(requests) == i + 1
        assert frame.camera is cameras[i]
        np.testing.assert_allclose(frame.rgb[..., 0], 2 * (1 + float(frame.time)))
    assert loaded == [0, 1, 2, 4]
    assert all(r() is None for r in refs)
    assert calls == [
        (source, *requests[i], 3) for i, pair in enumerate(((0,), (0, 1), (0, 1), (1, 2), (4,))) for source in pair
    ]


def test_transfer_callback_on_a_fixed_pose_cannot_reuse_stale_pixels():
    series = viz.VolumeSequence.from_times([0, 1], [scene(0), scene(1)])
    frames = series.render(
        origin(),
        lambda sample: viz.TransferFunction().constant(color="red", strength=1 + float(sample.time)),
        times=[0, 0.25, 0.5, 1],
    )
    np.testing.assert_allclose([f.rgb[0, 0, 0] for f in frames], [2, 2.5, 3, 4])


def test_snapshots_only_load_exact_sources_one_at_a_time():
    loaded, refs = [], []

    def load(i):
        assert all(ref() is None for ref in refs)
        loaded.append(i)
        result = scene(i)
        refs.append(weakref.ref(result))
        return result

    series = viz.VolumeSequence((i, lambda i=i: load(i)) for i in range(4))
    cameras = path(5)
    selected = series.timeline(cameras, times=[0.25, 1, 1.25, 2.75, 3]).snapshots()
    assert not loaded
    first, volume = next(selected)
    assert first.is_snapshot and first.camera is cameras[1] and first.source_indices == (1, 1)
    assert loaded == [1] and isinstance(volume, viz.Scene)
    del volume
    last, volume = next(selected)
    assert last.is_snapshot and last.camera is cameras[4] and last.source_indices == (3, 3)
    assert loaded == [1, 3] and isinstance(volume, viz.Scene)
    del volume
    assert list(selected) == []
    assert list(series.timeline(origin(), times=[0.25, 1.75]).snapshots()) == []
    assert loaded == [1, 3] and all(ref() is None for ref in refs)


@pytest.mark.parametrize(
    "times",
    [
        [],
        [-1, 1],
        [0, 2],
        [0.9, 0.1],
        [0.1, "100 Myr"],
        [0, np.nan],
        [0, np.inf],
        [0, True],
        [0, np.ma.masked],
        np.ma.array([0, 1], mask=[False, True]),
        np.zeros((2, 1)),
    ],
)
def test_bad_output_times_fail_before_loading(times):
    series = viz.VolumeSequence((i, lambda: pytest.fail("loaded a scene")) for i in range(2))
    with pytest.raises(ValueError):
        list(series.render(origin(), transfer(), times=times))


def test_path_arity_and_ambiguous_schedules_fail_before_loading():
    series = viz.VolumeSequence((i, lambda: pytest.fail("loaded a scene")) for i in range(2))
    cameras = path(3)
    for options in ({}, {"times": [0, 1]}, {"dissolve_frames": 4}, {"times": [0, 0.5, 1], "dissolve_frames": 3}):
        with pytest.raises(ValueError):
            list(series.render(cameras, transfer(), **options))
    with pytest.raises(TypeError, match="TransferFunction"):
        next(series.render(path(2), lambda sample: None))
