"""Finite SPH camera columns and moments against analytic and individual gas sightlines."""

import json

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate.store import ValueCodec
from pynbodyext.properties import Sightline
from pynbodyext.util import _sph_chords


def pair():
    return {
        "pos": SimArray([[0, 0, 0], [0, 0, 2000]], "pc"),
        "mass": SimArray([0.5, 1.5], "2 Msol"),
        "rho": SimArray([1e-9, 3e-9], "Msol pc^-3"),
        "hsml": SimArray([1000, 1000], "pc"),
        "temp": SimArray([10.0, 30.0], "K"),
    }


def camera():
    return viz.Camera((0, 0, 1), (0, 0, 1), (9, 1), 2, (3, 1), north=(0, 1, 0))


@pytest.mark.parametrize("fallback", [False, True])
def test_half_kernels_weighted_moments_and_shared_traversal(fallback, monkeypatch):
    if fallback:
        monkeypatch.setattr("pynbodyext.imaging.volume.transfer._volume_kernel", lambda name: None)
    calls = []
    original = _sph_chords._integrate

    def counted(impact, *args):
        calls.append(len(impact))
        return original(impact, *args)

    monkeypatch.setattr(_sph_chords, "_integrate", counted)
    data = pair()
    scene = viz.scene(data).sph(fields=("temp",), smooth="hsml")
    request = (
        viz.view(camera())
        .integral("rho")
        .mean("temp")
        .weight_integral("temp", weight="rho")
        .weight_integral("temp", name="length")
        .query("temp.mean@rho", "temp.std@rho", "temp.variance@rho", "temp.rms@rho", "temp.p50@rho")
    )
    # Positions, geometry and selected fields are a detached snapshot.
    for field in data.values():
        field[:] = 0
    observed = scene.observe(request)
    assert calls == [2]
    assert observed.geometry == "sph" and observed.camera == camera().to_dict()
    assert observed.bands is observed.coverage is observed.transmittance is None
    # The central integral of a cubic spline is 3 / (2 pi h²).
    # These two particles have unit volume and contribute exactly half each.
    expected = {
        "rho": (3 / np.pi, "Msol kpc^-2"),
        "temp_mean": (20, "K"),
        "temp_weight_integral": (3 / np.pi, "Msol kpc^-2"),
        "length": (1.5 / np.pi, "kpc"),
        "temp.mean@rho": (25, "K"),
        "temp.std@rho": (np.sqrt(75), "K"),
        "temp.variance@rho": (75, "K^2"),
        "temp.rms@rho": (np.sqrt(700), "K"),
        "temp.p50@rho": (30, "K"),
    }
    for name, mode, field, weight in request.projections:
        image = observed.image(name)
        center, unit = expected[name]
        assert image.units.ratio(unit) == pytest.approx(1)
        empty = 0 if mode == "weight_integral" else np.nan
        np.testing.assert_allclose(image.data, [[empty, center, empty]], rtol=1e-12)
        direct = scene.project(camera(), field=field, statistic=mode, weight_field=weight, batch_size=1)
        np.testing.assert_allclose(direct.data, image.data)
    np.testing.assert_allclose(scene.project(camera()).data, observed.image("rho").data)


def gas_sample():
    rng = np.random.default_rng(1024)
    gas = pynbody.new(gas=45)
    xyz = rng.uniform(-2, 2, (len(gas), 3))
    xyz[:3] = [[0, 0, 0], [0, 0, -0.45], [0.01, 0.01, 2.3]]
    gas["pos"] = SimArray(xyz, "kpc")
    gas["vel"] = SimArray(rng.normal(size=xyz.shape), "km s^-1")
    gas["mass"] = SimArray(rng.uniform(1, 4, len(gas)), "Msol")
    gas["rho"] = SimArray(rng.uniform(1, 2, len(gas)), "Msol kpc^-3")
    gas["n_ion"] = SimArray(rng.uniform(1, 5, len(gas)), "cm^-3")
    h = np.geomspace(0.01, 0.9, len(gas))
    h[:3] = [0.65, 0.4, 0.6]
    gas["smooth"] = SimArray(h, "kpc")
    return gas


@pytest.mark.parametrize("kind", ["orthographic", "perspective", "panorama", "fisheye"])
def test_clipped_columns_and_velocities_against_individual_sightlines(kind):
    gas = gas_sample()
    origin, normal, resolution = (0, 0, 0), (1, -2, 3), (9, 7)
    if kind == "orthographic":
        cam = viz.Camera(origin, normal, (1.5, 1), 2, resolution)
    elif kind == "perspective":
        cam = viz.Camera.perspective(origin, normal, (130, 85), 2, resolution, near=0.1)
    else:
        cam = getattr(viz.Camera, kind)(origin, normal, 2, resolution, near=0.1)
    scene = viz.scene(gas).sph(fields=("n_ion", "vx", "vy", "vz"))
    view = (
        viz.view(cam)
        .vector("v", components=("vx", "vy", "vz"))
        .integral("n_ion")
        .mean("v.los", weight="n_ion")
        .std("v.los", weight="n_ion")
        .weight_integral("v.los", weight="n_ion")
    )
    obs = scene.observe(view, batch_size=11)
    assert obs.vectors == view.vectors
    column = obs.image("n_ion")
    assert column.shape == resolution[::-1]
    factor = column.units.ratio("cm^-2")
    for name, mode, *_ in view.projections:
        invalid = obs.image(name).data[~cam.valid_pixels.T]
        np.testing.assert_allclose(invalid, 0 if mode == "weight_integral" else np.nan)
    np.testing.assert_allclose(
        obs.image("v.los_weight_integral").data[cam.valid_pixels.T], column.data[cam.valid_pixels.T]
    )
    starts, ends = cam.rays()
    for pixel in np.flatnonzero(cam.valid_pixels.ravel())[::4]:
        x, y = np.unravel_index(pixel, resolution)
        ref = Sightline(starts[pixel], ends[pixel], "n_ion")(gas)
        weights = np.asarray(ref["particle_column"])
        vel = np.asarray(ref["velocity"])
        mean = np.average(vel, weights=weights)
        std = np.sqrt(np.average((vel - mean) ** 2, weights=weights))
        np.testing.assert_allclose(column.data[y, x] * factor, float(ref["column_density"]), rtol=2e-11)
        np.testing.assert_allclose(obs.image("v.los_mean").data[y, x], mean, atol=1e-11)
        np.testing.assert_allclose(obs.image("v.los_std").data[y, x], std, atol=1e-11)


def test_centres_outside_both_faces_and_detector_can_contribute():
    data = {
        "pos": [[0, 0, -0.1], [0, 0, 2.1], [0.6, 0, 1], [0, 0, 4]],
        "mass": [1, 1, 1, 1],
        "smooth": [0.5, 0.5, 0.5, 1],
        "rho": [1, 1, 1, 1],
        "tag": [1, 2, 3, 4],
    }
    scene = viz.scene(data).sph(fields=("tag",))

    def column(z, depth):
        cam = viz.Camera((0, 0, z), (0, 0, 1), 1, depth, 1)
        return scene.observe(viz.view(cam).integral("rho").minimum("tag").maximum("tag"))

    full = column(1, 2)
    assert full.image("tag_minimum").data.item() == 1
    assert full.image("tag_maximum").data.item() == 3
    first, second = (column(z, 1).image("rho").data for z in (0.5, 1.5))
    np.testing.assert_allclose(first, second, rtol=1e-12)
    np.testing.assert_allclose(full.image("rho").data, first + second, rtol=1e-12)


def test_finite_support_per_field_and_portable_storage(tmp_path):
    data = pair()
    data["temp"] = np.ma.array(data["temp"], mask=[True, False])
    data.update(
        vx=SimArray([3, 5], "km s^-1"), vy=SimArray([2000, 3000], "m s^-1"), vz=SimArray([1, np.nan], "km s^-1")
    )
    scene = viz.scene(data).sph(fields=("temp", "vx", "vy", "vz"), smooth="hsml")
    request = (
        viz.view(camera())
        .vector("v", components=("vx", "vy", "vz"))
        .query("v.los.mean", "v.vertical.mean", "v.horizontal.mean", "temp.mean@rho", "temp.weight_integral@rho")
    )
    obs = scene.observe(viz.View.from_dict(json.loads(json.dumps(request.to_dict()))))
    store = viz.HDF5Storage(tmp_path, threshold_bytes=0)
    codec = ValueCodec(portable_only=True)
    for result in (obs, store.read(store.write(obs)), codec.decode(codec.encode(obs))):
        assert result.geometry == "sph" and result.vectors == request.vectors
        # Portable ImageData stores the exact unit label as a string.
        assert str(result.image("temp.mean@rho").units) == "K"
        for name, expected in zip(request.projections, [1, 2, 3, 30, 2.25 / np.pi], strict=True):
            assert result.image(name[0]).data[0, 1] == pytest.approx(expected)


def test_reject_undefined_geometry_and_invalid_weights():
    data = dict(pair(), w=[-1, 2])
    scene = viz.scene(data).sph(fields=("w",), smooth="hsml")
    base = viz.view(camera())
    for view in (base.coverage("rho"), base.peak_depth("rho"), base.render(viz.TransferFunction())):
        with pytest.raises(ValueError, match="SPH"):
            scene.observe(view)
    with pytest.raises(ValueError, match="nonnegative"):
        scene.observe(base.mean("rho", weight="w"))
    with pytest.raises(KeyError, match="temp"):
        scene.observe(base.mean("temp"))
    with pytest.raises(ValueError, match="batch_size"):
        scene.project(camera(), batch_size=True)
    with pytest.raises(ValueError, match="gas"):
        viz.scene(pynbody.new(gas=1, dm=1)).sph()
    with pytest.raises(TypeError):
        viz.scene(viz.image([[1]])).sph()


@pytest.mark.parametrize(
    "name,values",
    [
        ("mass", [-1, 1]),
        ("rho", [1, 0]),
        ("hsml", [0, 1]),
        ("hsml", [np.inf, 1]),
        ("mass", np.ma.array([1, 3], mask=[False, True])),
        ("pos", [[0, 0, 0], [1, 0, np.nan]]),
        ("rho", [1]),
        ("temp", [[1, 2], [3, 4]]),
    ],
)
def test_invalid_particle_columns(name, values):
    data = pair()
    data[name] = values
    source = viz.scene(data)
    with pytest.raises(ValueError):
        source.sph(fields=("temp",), smooth="hsml")


def test_dense_rays_use_bounded_batches_without_dropping_overlapping_kernels(monkeypatch):
    scene = viz.scene(gas_sample()).sph()
    from pynbodyext.viz import sph_camera

    cam = viz.Camera.panorama((0, 0, 0), (0, 0, 1), 2, (18, 9))
    full = scene.project(cam)
    counts = []
    original = _sph_chords._integrate

    def counted(impact, *args):
        counts.append(len(impact))
        return original(impact, *args)

    monkeypatch.setattr(_sph_chords, "_integrate", counted)
    monkeypatch.setattr(sph_camera, "_PAIR_BUDGET", 45)
    bounded = scene.project(cam, batch_size=200)
    assert max(counts) <= 45
    np.testing.assert_allclose(bounded.data, full.data, rtol=1e-12)


def test_no_support_with_zero_mass_and_all_missed_kernels():
    for xyz, mass in (([[0, 0, 1]], [0]), ([[0, 0, 10]], [1]), ([[99, 0, 1]], [1])):
        source = {"pos": xyz, "mass": mass, "smooth": [0.1], "rho": [1]}
        request = viz.view(camera()).query("rho.integral", "rho.mean", "rho.weight_integral", "rho.p50")
        obs = viz.scene(source).sph().observe(request)
        for name, statistic, *_ in request.projections:
            np.testing.assert_allclose(obs.image(name).data, 0 if statistic == "weight_integral" else np.nan)


def test_explorer_replays_particles_and_focusses_at_an_explicit_depth():
    scene = viz.scene(gas_sample()).sph(fields=("vx", "vy", "vz"))
    cam = viz.Camera((0, 0, 0), (0, 0, 1), (3, 2), 3, (12, 8))
    view = viz.view(cam).vector("v", components=("vx", "vy", "vz")).integral("rho").mean("v.los", weight="rho")
    viewer = viz.explore(scene, view, preview_size=6)
    assert viewer.preview().shape == (4, 6)
    assert not viewer.preview().data.flags.writeable
    with pytest.warns(RuntimeWarning, match="SPH.*depth"):
        assert viewer.focus((6, 4)) is None
    assert viewer.camera.to_dict() == cam.to_dict()
    with pytest.raises(ValueError, match="SPH.*Sightline"):
        viewer.inspect((6, 4))
    with pytest.raises(ValueError, match="SPH.*Sightline"):
        viz.ray_profile(scene, cam, pixel=(6, 4))
    start, end = cam.rays(52, 53)
    np.testing.assert_allclose(viewer.focus((6, 4), depth="750 pc"), (0.75 * start + 0.25 * end)[0])
    viewer.record()
    viewer.rotate(42, 27)
    viewer.show_field("v.los_mean")
    viewer.stop()
    full = viewer.observe()
    assert full.geometry == "sph" and viewer.preview().shape == (8, 12)
    restored = viz.replay(json.loads(json.dumps(viewer.export_recipe())), source=scene)
    assert restored.field == "v.los_mean"
    for name, image in scene.observe(viewer.view).images.items():
        np.testing.assert_allclose(full.image(name).data, image.data)
        np.testing.assert_allclose(restored.observe().image(name).data, image.data)
    with pytest.raises(ValueError, match="SPH"):
        viz.explore(scene, viz.view(cam).coverage("rho"))


def test_empty_particle_selection_and_bare_geometry_columns():
    data = {"pos": np.empty((0, 3)), "mass": [], "rho": [], "smooth": []}
    scene = viz.scene(data).sph(fields=("mass", "smooth"))
    for key, unit in (("mass", "Msol"), ("smooth", "kpc")):
        image = scene.project(camera(), field=key, statistic="mean")
        assert image.units.ratio(unit) == pytest.approx(1)
        np.testing.assert_array_equal(image.data, np.nan)
    np.testing.assert_array_equal(scene.project(camera(), statistic="weight_integral").data, 0)


def test_snapshot_cosmological_scales_detached_once():
    gas = pynbody.new(gas=2)
    gas.properties.update(a=0.5, h=0.5)
    gas["pos"] = SimArray([[0, 0, 0], [0, 0, 2]], "kpc a h^-1")
    gas["smooth"] = SimArray([2, 2], "kpc a")
    gas["mass"] = SimArray([0.5, 1.5], "Msol h^-1")
    gas["rho"] = SimArray([0.5, 1.5], "Msol kpc^-3 a^-3 h^2")
    gas["scaled"] = SimArray([5.0, 15.0], "K a^-1")
    scene = viz.scene(gas).sph(fields=("scaled",))
    gas.properties.update(a=1, h=1)
    out = scene.observe(viz.view(camera()).integral("rho").mean("scaled", weight="rho"))
    np.testing.assert_allclose(out.image("rho").data[0, 1], 3 / np.pi)
    assert out.image("scaled_mean").units.ratio("K") == pytest.approx(1)
    np.testing.assert_allclose(out.image("scaled_mean").data[0, 1], 25)


@pytest.mark.parametrize("orthographic", [True, False])
def test_tiny_kernels_centred_on_rounded_camera_endpoints(orthographic):
    # World coordinates can lose an ulp in constructing a ray. Intersect the
    # actual segment returned by Camera.rays even if its ideal depth differs.
    center = (9.8e6, 7e6, 7.5e6)
    if orthographic:
        cam = viz.Camera(center, (1, -2, 3), (12, 8), 30, (18, 12))
    else:
        cam = viz.Camera.perspective(center, (1, -2, 3), (150, 100), 30, (18, 12), near=0.5)
    pos = np.vstack(cam.rays())
    h = np.full(len(pos), 1e-10)
    scene = viz.scene({"pos": pos, "mass": np.ones(len(pos)), "rho": np.ones(len(pos)), "smooth": h}).sph()
    np.testing.assert_allclose(scene.project(cam, batch_size=17).data * h[0] ** 2, 1.5 / np.pi, rtol=1e-12)


def test_single_sightline_and_camera_resolve_narrow_kernel_at_oblique_far_endpoint():
    cam = viz.Camera((0, 0, 0), (1, 1, 1), 1, 1000, 1)
    start, end = cam.rays()
    gas = pynbody.new(gas=1)
    gas["pos"] = SimArray(end, "kpc")
    gas["mass"] = SimArray([1.0], "Msol")
    gas["rho"] = SimArray([1.0], "Msol kpc^-3")
    h = 1e-11
    gas["smooth"] = SimArray([h], "kpc")
    path = viz.scene(gas).sph().observe(viz.view(cam).weight_integral("rho")).image("rho_weight_integral")
    np.testing.assert_allclose(path.data.item() * h**2, 0.75 / np.pi, rtol=1e-12)
    for a, b in ((start[0], end[0]), (end[0], start[0])):
        sample = Sightline(a, b)(gas)
        np.testing.assert_array_equal(sample["impact_parameter"], [0])
        np.testing.assert_allclose(sample["path_length"].in_units("kpc"), [path.data.item()], rtol=1e-12)


def test_promote_positions_before_converting_float32_parsecs_to_kpc():
    # The integer number of parsecs is exact in float32. Rounding its value in
    # kpc at the same precision can move a narrow kernel entirely off the ray.
    pos = SimArray(np.array([[12345678, 0, 0]], dtype=np.float32), "pc")
    source = {"pos": pos, "mass": [1], "rho": [1], "smooth": [1e-4]}
    cam = viz.Camera((12345.678, 0, 0), (0, 0, 1), 1, 2, 1)
    column = viz.scene(source).sph().project(cam)
    np.testing.assert_allclose(column.data, 1.5 / (np.pi * 1e-8), rtol=1e-12)
    np.testing.assert_array_equal(pos, [[12345678, 0, 0]])


def test_orthographic_culling_keeps_half_kernels_at_wide_detector_endpoints():
    # Transverse offsets dominate roundoff in the axial slab test here.
    cam = viz.Camera((0, 0, 0), (1, -2, 3), (1.2e7, 8e6), 3, (18, 12))
    pos = np.vstack(cam.rays())
    h = np.full(len(pos), 1e-10)
    data = {"pos": pos, "mass": np.ones(len(pos)), "rho": np.ones(len(pos)), "smooth": h}
    column = viz.scene(data).sph().project(cam, batch_size=17)
    np.testing.assert_allclose(column.data * h[0] ** 2, 1.5 / np.pi, rtol=1e-12)
