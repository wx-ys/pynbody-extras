"""Shared physical ray statistics, units and portable observation recipes."""

import hashlib
import json

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.bins.observations import ObservationPlan
from pynbodyext.imaging.volume import transfer
from pynbodyext.imaging.volume._reduce import reduce_projections


def slabs(mesh):
    v = SimArray([1.0, 3, 3], "km s^-1")
    w = SimArray([2.0, 3, 0], "Msol kpc^-3")
    if mesh:
        return viz.VoronoiVolume([[0, 0, z] for z in (0.5, 1.5, 4.5)], v=v, w=w)
    return viz.grid(
        {"v": v[None, :, None], "w": w[None, :, None]},
        axes=("y", "z", "x"),
        edges=([-0.5, 0.5], [0, 1, 3, 4], [-0.5, 0.5]),
    )


def request(cam):
    return (
        viz.view(cam)
        .std("v", weight="w")
        .variance("v", weight="w")
        .minimum("v")
        .maximum("v")
        .peak_depth("v")
        .weight_integral("v", weight="w")
        .weight_integral("v", name="valid_length")
        .mean("v", weight="w")
    )


@pytest.mark.parametrize("mesh", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
def test_nonuniform_segments_single_shared_and_clipped_depth(mesh, fallback, monkeypatch):
    if fallback:
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    volume = slabs(mesh)
    cam = viz.Camera((0, 0, 2), (0, 0, 1), (3, 1), 4 if mesh else 6, (3, 1))
    view = request(cam)
    rendered = view.render(viz.TransferFunction().constant(color="red").opacity("w", reference=1, strength=1e5))
    obs = viz.View.from_dict(json.loads(json.dumps(rendered.to_dict()))).apply(volume, batch_size=2)
    expected = {
        "v_std": (np.sqrt(0.75), "km s^-1"),
        "v_variance": (0.75, "km^2 s^-2"),
        "v_minimum": (1, "km s^-1"),
        "v_maximum": (3, "km s^-1"),
        "v_peak_depth": (2 if mesh else 3, "kpc"),
        "v_weight_integral": (8, "Msol kpc^-2"),
        "valid_length": (4, "kpc"),
        "v_mean": (2.5, "km s^-1"),
    }
    for name, stat, key, weight in view.projections:
        value, unit = expected[name]
        image = obs.image(name)
        assert image.units.ratio(unit) == pytest.approx(1)
        exterior = value if mesh else 0 if stat == "weight_integral" else np.nan
        np.testing.assert_allclose(image.data, [[exterior, value, exterior]])
        direct = volume.project(cam, field=key, statistic=stat, weight_field=weight)
        np.testing.assert_allclose(direct.data, image.data)
        assert direct.units == image.units
        single = viz.View(cam, ((name, stat, key, weight),)).apply(volume)
        np.testing.assert_allclose(single.image(name).data, image.data)


def test_missing_support_and_stable_population_variance():
    v = np.array([1e16, 1e16 + 2, np.nan, np.inf, -1, 4, 2, np.nan])
    w = np.array([1, 1, 1, 0, np.nan, 0, np.inf, 3])
    specs = request(viz.Camera((0, 0, 0), (0, 0, 1), 1, 1, 1)).projections[:-1]
    results = reduce_projections(
        {"v": v, "w": w},
        specs,
        np.ones(8),
        np.array([0, 0, 2, 4, 8, 8]),
        np.full(5, 4.0),
        cartesian=True,
        entry_depths=np.array([0, 1, 1, 0.25, 0]),
    )
    # The two extrema differ by a single float64 step.
    np.testing.assert_array_equal(results[2:4, 1], v[:2])
    np.testing.assert_allclose(
        results,
        [
            [np.nan, 1, np.nan, np.nan, np.nan],
            [np.nan, 1, np.nan, np.nan, np.nan],
            [np.nan, v[0], np.nan, -1, np.nan],
            [np.nan, v[1], np.nan, 4, np.nan],
            [np.nan, 2.5, np.nan, 1.75, np.nan],
            [0, 2, 0, 0, 0],
            [0, 2, 0, 3, 0],
        ],
    )


@pytest.mark.parametrize("periodic", [False, True])
def test_batched_oblique_grid_statistics_match_single_outputs(periodic):
    rng = np.random.default_rng(238)
    fields = {"v": rng.normal(size=(5, 3, 2)), "w": rng.random((5, 3, 2))}
    fields["v"][2, 1, 1] = np.nan
    fields["w"][2, 0, 1] = np.inf
    volume = viz.grid(fields, edges=([-1, -0.7, -0.4, 0, 0.8, 1], [-1, -0.25, 0.3, 1], [-1, 0, 1]), periodic=periodic)
    cam = viz.Camera((0.3, 0.2, 0), (-0.2, 0.5, -1), (4, 3), 6, (13, 17))
    view = request(cam)
    measured = view.apply(volume, batch_size=11)
    for name, statistic, key, weight in view.projections:
        ref = volume.project(cam, field=key, statistic=statistic, weight_field=weight)
        np.testing.assert_allclose(measured.image(name).data, ref.data, rtol=1e-11, atol=1e-13)


def test_fisheye_excluded_pixels_and_missing_fields():
    volume = slabs(True)
    cam = viz.Camera.fisheye((0, 0, 0), (0, 0, 1), 4, 16)
    result = request(cam).apply(volume, batch_size=13)
    excluded = ~cam.valid_pixels.T
    assert excluded.any()
    for name, statistic, *_ in result.projections:
        expected = 0.0 if statistic == "weight_integral" else np.nan
        np.testing.assert_allclose(result.image(name).data[excluded], expected)
    with pytest.raises(KeyError):
        viz.view(cam).std("v", weight="unknown").apply(volume)
    with pytest.raises(ValueError, match="nonnegative"):
        grid = slabs(False)
        grid["w"][0, 1, 0] = -1
        viz.view(cam).variance("v", weight="w").apply(grid)


def test_dispersion_retains_small_weights_and_representable_large_values():
    result = reduce_projections(
        {"v": np.array([0, 1e240, -1e308, 1e308]), "w": np.array([1e200, 1e-300, 1.0, 1.0])},
        [("v_std", "std", "v", "w")],
        np.ones(4),
        np.array([0, 2, 4]),
        np.full(2, 2.0),
        cartesian=True,
    )
    np.testing.assert_allclose(result[0], [1e-10, 1e308], rtol=1e-13, atol=0)


def test_reconstructed_weight_and_unweighted_extrema():
    cam = viz.Camera((0, 0, 0), (0, 0, 1), 1, 2, (3, 2))
    mesh = viz.VoronoiVolume([[0, 0, 0]], v=[4.0], w=[0.0])
    mesh = mesh.with_gradients(gradients={"w": [[0, 0, 2]]}, limit=False)
    # Positive part of w = 2z on [-1, 1] integrates to one.
    view = viz.view(cam).weight_integral("v", weight="w").std("v")
    np.testing.assert_allclose(view.apply(mesh).image("v_weight_integral").data, 1)
    for single, name, expected in (
        (viz.view(cam).peak_depth("w"), "w_peak_depth", 2.0),
        (viz.view(cam).variance("v", weight="w"), "v_variance", 0.0),
    ):
        np.testing.assert_allclose(single.apply(mesh).image(name).data, expected)
        np.testing.assert_allclose(single.mean("v").apply(mesh).image(name).data, expected)
    with pytest.raises(ValueError, match="weight"):
        viz.View(cam, (("bad", "minimum", "v", "w"),))
    with pytest.raises(ValueError, match="distinct"):
        view.std("v")


def test_recipe_identity_and_portable_storage(tmp_path, monkeypatch):
    cam = viz.Camera([0, 0, 0], [0, 0, 1], 1, 2, 1)

    def volume():
        x, y, z = (Bin1D(k, edges=[-1, 0, 1]) for k in "xyz")
        return (x @ y @ z)["mass.sum.density"].volume

    # Keep the post-ADR-067, pre-ADR-096 address as a historical control.
    with monkeypatch.context() as previous:
        previous.setattr(Bin1D, "signature_version", 0)
        previous.setattr(ObservationPlan, "signature_version", 0)
        original = viz.view(cam).integral().mean().coverage()(volume()).signature_key
        assert CalculatorBase.from_key(original).signature_key == original
    assert hashlib.sha256(original.encode()).hexdigest() == (
        "e63bc782539ffe5f181ae1f768c0482841dffade72272a2291a7ce20a32fe453"
    )
    source = volume()
    current = viz.view(cam).integral().mean().coverage()(source).signature_key
    assert "core.calculate." not in current and current != original
    assert CalculatorBase.from_key(current).signature_key == current
    with pytest.raises(ValueError, match="ObservationPlan.*signature version 0 differs from current"):
        CalculatorBase.from_key(original)
    with monkeypatch.context() as previous:
        previous.setattr(ObservationPlan, "signature_version", 0)
        with pytest.raises(ValueError, match="Bin1D.*signature version 0 differs from current"):
            CalculatorBase.from_key(original)
    sim = pynbody.new(gas=2)
    sim["pos"] = SimArray([[0.2, 0.2, -0.5], [0.2, 0.2, 0.5]], "kpc")
    sim["mass"] = SimArray([1.0, 5.0], "Msol")
    plan = viz.view(cam).std(name="spread").peak_depth()(source)
    assert plan.signature_key != viz.view(cam).variance(name="spread").peak_depth()(source).signature_key
    measured = CalculatorBase.from_key(plan.signature_key)(sim)
    store = viz.HDF5Storage(tmp_path, threshold_bytes=0)
    loaded = store.read(store.write(measured))
    np.testing.assert_allclose(loaded.image("spread").data, 2)
    np.testing.assert_allclose(loaded.image("values_peak_depth").data, 1.5)
    np.testing.assert_allclose(plan.image("spread")(sim).data, loaded.image("spread").data)
