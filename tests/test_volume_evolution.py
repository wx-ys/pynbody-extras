"""Physical snapshot times and bounded cross-dissolves through one fixed camera."""

import weakref

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import VolumeData
from pynbodyext.imaging.volume import (
    Camera,
    EvolutionFrame,
    JointScene,
    RenderResult,
    StellarLayer,
    TransferFunction,
    VolumeSequence,
    VoronoiVolume,
)


def view():
    return Camera([0, 0, 0], [0, 0, 1], (3, 2), 2, (3, 2))


def slab(rho):
    return VolumeData(axes=("x", "y", "z"), edges=([-2, 2], [-2, 2], [-1, 1]), rho=SimArray([[[rho]]], "Msol kpc^-3"))


def transfer():
    return (
        TransferFunction()
        .constant(color="red", weight_field="rho", reference="1 Msol kpc^-3")
        .opacity("rho", reference="1 Msol kpc^-3", strength=0.05)
    )


def test_native_frames_keep_physical_times_and_render_result_contract():
    camera, tf = view(), transfer()
    source = [slab(2), VoronoiVolume([[0, 0, 0]], rho=SimArray([5], "Msol kpc^-3")), slab(7)]
    times = [20 * units.Myr, SimArray(0.3, "Gyr"), "700 Myr"]
    series = VolumeSequence(zip(times, source, strict=True))
    assert len(series) == 3
    times[1][...] = 10
    np.testing.assert_allclose(series.times.in_units("Myr"), [20, 300, 700])
    for i, (frame, scene) in enumerate(zip(series.render(camera, tf), source, strict=True)):
        native = scene.render(camera, tf)
        assert isinstance(frame, RenderResult) and isinstance(frame, EvolutionFrame)
        assert frame.camera is camera and frame.is_snapshot
        assert frame.time.in_units("Gyr") == pytest.approx([0.02, 0.3, 0.7][i])
        assert frame.source_indices == (i, i) and frame.fraction == 0
        np.testing.assert_array_equal(frame.rgb, native.rgb)
        np.testing.assert_array_equal(frame.coverage, native.coverage)
        np.testing.assert_array_equal(frame.transmittance, native.transmittance)
        np.testing.assert_array_equal(frame.to_rgb(white=10), native.to_rgb(white=10))


def test_dissolve_in_linear_frame_space_at_uniform_times_and_before_clipping():
    camera, tf = view(), transfer()
    sources = [slab(2), slab(5), slab(np.nan)]
    series = VolumeSequence(zip([0, "1000 Myr", "4 Gyr"], sources, strict=True))
    frames = list(series.render(camera, tf, dissolve_frames=5))
    assert [float(frame.time) for frame in frames] == pytest.approx(range(5))
    assert [frame.is_snapshot for frame in frames] == [True, True, False, False, True]
    assert [frame.source_indices for frame in frames] == [(0, 0), (1, 1), (1, 2), (1, 2), (2, 2)]
    assert [frame.fraction for frame in frames] == pytest.approx([0, 0, 1 / 3, 2 / 3, 0])
    assert frames[2].rgb[0, 0, 0] > 1
    for name in ("rgb", "transmittance", "coverage"):
        left, right = getattr(frames[1], name), getattr(frames[-1], name)
        np.testing.assert_allclose(getattr(frames[2], name), (2 * left + right) / 3)
        np.testing.assert_allclose(getattr(frames[3], name), (left + 2 * right) / 3)


def test_exact_samples_after_unit_rounding_are_not_marked_as_blends():
    series = VolumeSequence([("100 Myr", slab(0)), ("300 Myr", slab(2)), ("500 Myr", slab(3))])
    frames = list(series.render(view(), transfer(), dissolve_frames=3))
    assert all(frame.is_snapshot for frame in frames)
    assert frames[1].source_indices == (1, 1)
    assert frames[1].time == series.times[1]


def test_times_vector_converts_units_before_numpy_scalar_indexing():
    times = SimArray([10, 30], "Myr")
    sequence = VolumeSequence.from_times(times, [slab(1), slab(2)])
    np.testing.assert_allclose(sequence.times, [0.01, 0.03])
    np.testing.assert_array_equal(times, [10, 30])
    with pytest.raises(ValueError):
        VolumeSequence.from_times(times, [slab(1)])
    with pytest.raises(ValueError):
        VolumeSequence.from_times(np.ma.array(times, mask=[False, True]), [slab(1), slab(2)])


def test_elapsed_time_origin_is_preserved_across_zero():
    sequence = VolumeSequence([(-0.3, slab(1)), (0, slab(2)), (0.1, slab(3))])
    frames = list(sequence.render(view(), transfer(), dissolve_frames=5))
    assert frames[3].source_indices == (1, 1)
    assert float(frames[3].time) == 0.0


def test_moving_star_dissolves_after_foreground_absorption_without_inventing_a_position():
    snapshots = []
    for time, x, rho in [(10, -1, 2), (30, 1, 6)]:
        sim = pynbody.new(star=1)
        sim.properties["time"] = time * units.Myr
        sim["pos"] = SimArray([[x, 0, 0]], "kpc")
        sim["mass"] = SimArray([2.0], "Msol")
        stars = StellarLayer.from_stars(sim.s, reference="1 Msol", color="red")
        snapshots.append((sim.properties["time"], JointScene(slab(rho), stars)))
    camera = Camera([0, 0, 0], [0, 0, 1], (3, 1), 2, (3, 1))
    tf = TransferFunction().opacity("rho", reference="2 Msol kpc^-3")
    frames = list(VolumeSequence(snapshots).render(camera, tf, dissolve_frames=3))
    middle = frames[1]
    assert not middle.is_snapshot and middle.time.in_units("Myr") == pytest.approx(20)
    np.testing.assert_allclose(middle.rgb[0, :, 0], [np.exp(-1), 0, np.exp(-3)])
    np.testing.assert_allclose(middle.transmittance, (np.exp(-2) + np.exp(-6)) / 2)


def test_lazy_loaders_are_released_and_only_adjacent_frames_are_cached():
    camera, tf = view(), transfer()
    loads, renders, scenes, images = [], [], [], []

    class Scene:
        def __init__(self, i):
            self.i = i

        def render(self, cam, function, *, batch_size):
            assert cam is camera and function is tf
            renders.append((self.i, batch_size))
            frame = slab(self.i).render(cam, function, batch_size=batch_size)
            images.append(weakref.ref(frame.rgb))
            return frame

    def load(i):
        loads.append(i)
        scene = Scene(i)
        scenes.append(weakref.ref(scene))
        return scene

    series = VolumeSequence((i, lambda i=i: load(i)) for i in range(3))
    frames = series.render(camera, tf, dissolve_frames=5, batch_size=3)
    assert loads == []
    first = next(frames)
    assert loads == [0] and scenes[0]() is None
    first.rgb[...] = 99
    middle = next(frames)
    assert loads == [0, 1] and scenes[1]() is None
    np.testing.assert_allclose(middle.rgb, slab(1).render(camera, tf).rgb / 2)
    del first, middle
    assert next(frames).source_indices == (1, 1)
    assert next(frames).source_indices == (1, 2)
    assert images[0]() is None and scenes[2]() is None
    assert next(frames).source_indices == (2, 2)
    assert list(frames) == []
    assert renders == [(0, 3), (1, 3), (2, 3)]
    assert all(ref() is None for ref in images)
    assert len(list(series.render(camera, tf, dissolve_frames=2))) == 2
    assert loads == [0, 1, 2, 0, 2]


@pytest.mark.parametrize(
    "times", [[], [1, 1], [2, 1], [1, "1000 Myr"], [np.inf], [np.nan], [np.ma.masked], [True], [[2]]]
)
def test_invalid_times_before_loading_scenes(times):
    with pytest.raises(ValueError):
        VolumeSequence((t, lambda: pytest.fail("loaded invalid time")) for t in times)


def test_incompatible_time_units():
    with pytest.raises((units.UnitsException, ValueError)):
        VolumeSequence([("2 kpc", slab(2))])


@pytest.mark.parametrize(
    "options", [{"dissolve_frames": 1}, {"dissolve_frames": True}, {"dissolve_frames": 2.5}, {"batch_size": -1}]
)
def test_invalid_render_parameters(options):
    series = VolumeSequence([(0, slab(1)), (1, slab(2))])
    with pytest.raises(ValueError):
        next(series.render(view(), transfer(), **options))


def test_single_snapshot_and_invalid_inputs():
    series = VolumeSequence([(0, slab(1))])
    assert len(list(series.render(view(), transfer()))) == 1
    with pytest.raises(ValueError):
        next(series.render(view(), transfer(), dissolve_frames=2))
    with pytest.raises(TypeError):
        VolumeSequence([(0, None)])
    with pytest.raises(TypeError):
        next(VolumeSequence([(0, lambda: None)]).render(view(), transfer()))
    with pytest.raises(TypeError):
        next(series.render(None, transfer()))
    with pytest.raises(TypeError):
        next(series.render(view(), None))


def test_mismatched_camera_and_unresolved_time_grid():
    class WrongView:
        def render(self, camera, tf, *, batch_size):
            return slab(1).render(view(), tf)

    with pytest.raises(ValueError, match="camera"):
        next(VolumeSequence([(0, WrongView())]).render(view(), transfer()))
    tightly_spaced = VolumeSequence([(1e16, slab(1)), (1e16 + 2, slab(2))])
    with pytest.raises(ValueError):
        list(tightly_spaced.render(view(), transfer(), dissolve_frames=4))
