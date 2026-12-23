"""One geometric traversal supplies every output of a camera observation."""

import importlib

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz

rendering = importlib.import_module("pynbodyext.imaging.volume.render")


def camera(tilted=False, perspective=False):
    if perspective:
        return viz.Camera.perspective((0, 0, -3), (0.1, 0, 1), (65, 50), 6, (7, 5), near=0.1)
    return viz.Camera((0, 0, 0), (0.2, -0.5, 1) if tilted else (0, 0, 1), (4, 3), 4, (7, 5))


def grid(periodic=False):
    z, x, y = np.indices((4, 3, 2))
    return viz.grid(
        {
            "rho": 1.0 + x + 2 * y + z,
            "temp": np.where(x + z == 2, np.nan, 6.0 + y - z),
            "weight": np.where(x == 0, np.nan, z * 1.0),
        },
        axes=("z", "x", "y"),
        edges=([-1, -0.4, 0, 0.8, 1], [-1, -0.25, 0.3, 1], [-1, 0, 1]),
        units={"temp": "K", "rho": "Msol kpc^-3"},
        periodic=periodic,
    )


def mesh(gradients=False):
    sites = np.indices((2, 2, 2)).reshape(3, -1).T - 0.5
    rho = SimArray(np.arange(1.0, 9.0), "Msol kpc^-3")
    temp = SimArray([np.nan, 3, 4, 5, -1, 2, 3, 7], "K")
    # Input weights must be admissible. The reconstructed slope still crosses zero.
    volume = viz.VoronoiVolume(sites, rho=rho, temp=temp, weight=np.maximum(0, np.arange(-2.0, 6.0)))
    if gradients:
        volume = volume.with_gradients(
            gradients={"rho": np.tile([0.2, 0.1, 0.4], (8, 1)), "weight": np.tile([0, 0, 2.0], (8, 1))}, limit=False
        )
    return volume


def request(cam, rgb=True):
    view = (
        viz.view(cam)
        .integral("rho")
        .mean("rho", name="density")
        .mean("temp", weight="rho", name="mass_weighted")
        .mean("temp", weight="weight", name="weighted")
        .coverage("temp")
        .integral("temp", name="sum")
        .coverage("rho")
    )
    tf = viz.TransferFunction().constant(color="red", weight_field="rho", reference="1 Msol kpc^-3")
    return view.render(tf.opacity("rho", reference="1 Msol kpc^-3", strength=50.0)) if rgb else view


def reference(volume, view, stars=None):
    images = {
        out: volume.project(view.camera, field=key, statistic=stat, weight_field=weight)
        for out, stat, key, weight in view.projections
    }
    return images, volume.render(view.camera, view.transfer, stars=stars) if view.transfer else None


def check(result, expected):
    images, frame = expected
    assert result.images.keys() == images.keys()
    for key, ref in images.items():
        data = result.image(key)
        assert data.units == ref.units
        assert data.label == ref.label
        assert (data.x_label, data.y_label, data.x_units, data.y_units) == (
            ref.x_label,
            ref.y_label,
            ref.x_units,
            ref.y_units,
        )
        np.testing.assert_array_equal(data.x_edges, ref.x_edges)
        np.testing.assert_array_equal(data.y_edges, ref.y_edges)
        np.testing.assert_allclose(data.data, ref.data, rtol=2e-11, atol=2e-12, equal_nan=True)
    if frame is None:
        assert result.bands is result.transmittance is result.coverage is None
    else:
        for name in ("rgb", "transmittance", "coverage"):
            np.testing.assert_allclose(getattr(result.to_frame(), name), getattr(frame, name), rtol=2e-11, atol=2e-12)


@pytest.mark.parametrize("gradients", [False, True])
@pytest.mark.parametrize("rgb", [False, True])
def test_one_mesh_walk_per_pixel(monkeypatch, gradients, rgb):
    volume = mesh(gradients)
    view = request(camera(tilted=True), rgb)
    stars = viz.StellarLayer([[0, 0, -1], [0.3, 0, 0.3]], [[1, 0, 0], [0, 0, 1]])
    expected = reference(volume, view, stars)
    calls = []
    trace = volume._trace

    def count(a, b):
        calls.append(len(a))
        return trace(a, b)

    monkeypatch.setattr(volume, "_trace", count)
    result = viz.scene(viz.JointScene(volume, stars)).observe(view)
    assert calls == [35]
    check(result, expected)


@pytest.mark.parametrize(
    "tilted, perspective, periodic", [(False, False, False), (True, False, True), (False, True, False)]
)
@pytest.mark.parametrize("rgb", [False, True])
def test_shared_grid_batches(monkeypatch, tilted, perspective, periodic, rgb):
    source = grid(periodic)
    view = request(camera(tilted, perspective), rgb)
    stars = viz.StellarLayer([[0, 0, 0]], [[1, 0, 0]])
    expected = reference(source, view, stars)
    calls = []
    segments = rendering._segments

    def count(source, cam, first, stop):
        calls.append(stop - first)
        return segments(source, cam, first, stop)

    def independent(*args, **kwargs):
        pytest.fail("Shared views may not dispatch per-field projections")

    monkeypatch.setattr(rendering, "_segments", count)
    monkeypatch.setattr(viz.VolumeData, "project", independent)
    # Check the Python geometry path explicitly, including empty clipped rays.
    kernel = rendering._transfer._volume_kernel
    monkeypatch.setattr(
        rendering._transfer, "_volume_kernel", lambda name: None if name == "grid_segments" else kernel(name)
    )
    result = viz.scene(viz.JointScene(source, stars)).observe(view, batch_size=8)
    assert calls == [8, 8, 8, 8, 3]
    check(result, expected)


def test_projection_weight_rules_and_batch_size():
    volume = grid()
    volume["weight"][0, 0, 0] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        request(camera()).apply(volume)
    for bad in (0, True, 1.2, np.timedelta64(1, "s")):
        with pytest.raises(ValueError, match="batch_size"):
            request(camera()).apply(mesh(), batch_size=bad)


def test_native_segments_and_reducer_share_geometry(monkeypatch):
    from native_helpers import require_native

    from pynbodyext.imaging.volume import transfer

    require_native()
    calls = []
    original = transfer._volume_kernel

    def track(name):
        if name not in ("grid_segments", "observation_moments"):
            return original(name)

        def call(*args, **kwargs):
            calls.append(name)
            return original(name)(*args, **kwargs)

        return call

    volume = grid()
    view = request(camera(tilted=True))
    expected = reference(volume, view)
    monkeypatch.setattr(transfer, "_volume_kernel", track)
    result = view.apply(volume, batch_size=12)
    assert calls == ["grid_segments", "observation_moments"] * 3
    check(result, expected)


def test_camera_sample_and_view_use_exact_snapshots_only(tmp_path):
    store = viz.HDF5Storage(tmp_path, threshold_bytes=0)
    volumes = [grid(), mesh()]
    ref = store.write(volumes[0])
    loaded = []

    def load(i):
        loaded.append(i)
        return viz.scene(store.read(ref)) if i == 0 else volumes[i]

    series = viz.VolumeSequence([("10 Myr", lambda: load(0)), ("50 Myr", lambda: load(1))])
    path = viz.CameraPath.orbit(camera(), 3, axis=(0, 1, 0), sweep=90, endpoint=True)
    timeline = series.timeline(path, times=SimArray([10, 25, 50], "Myr"))
    template = request(camera(tilted=True))
    results = viz.observe_timeline(timeline, template, batch_size=12)
    assert not loaded
    for i, (sample, observed) in enumerate(results):
        assert loaded == list(range(i + 1))
        assert sample.is_snapshot and sample.source_indices == (i, i)
        assert observed.camera == path[2 * i].to_dict()
        check(observed, reference(volumes[i], request(path[2 * i])))
        copy = store.read(store.write(observed))
        np.testing.assert_array_equal(copy.to_frame().rgb, observed.to_frame().rgb)
    assert loaded == [0, 1]
    assert template.camera.to_dict() == camera(tilted=True).to_dict()
    loaded.clear()
    frames = list(timeline.render(template.transfer))
    assert loaded == [0, 1]
    assert frames[1].fraction == pytest.approx(0.375)
    assert frames[1].camera is path[1]
    restored = store.read(store.write(frames[1]))
    assert not restored.is_snapshot
    assert restored.time.units == frames[1].time.units
    np.testing.assert_array_equal(restored.rgb, frames[1].rgb)
