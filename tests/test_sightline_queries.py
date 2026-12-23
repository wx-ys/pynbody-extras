"""Projection keys, physical percentiles and the native distribution boundary."""

import json

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.imaging.volume import transfer


def camera():
    return viz.Camera([0] * 3, [0, 0, 1], 1, 2, (2, 3))


def slab(split=False):
    values = [1.0, 3.0, 3.0] if split else [1.0, 3.0]
    weights = [1.0, 3.0, 3.0] if split else [1.0, 3.0]
    return viz.grid(
        {"v": SimArray([[values]], "km s^-1"), "rho": np.array([[weights]])},
        edges=([-1, 1], [-1, 1], [-1, 0, 0.5, 1] if split else [-1, 0, 1]),
    )


@pytest.mark.parametrize("fallback", [False, True])
def test_named_query_and_subdivision(fallback, monkeypatch, tmp_path):
    if fallback:
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    keys = {
        "v.mean@rho": 2.5,
        "v.disp@rho": np.sqrt(0.75),
        "v.variance@rho": 0.75,
        "v.rms@rho": np.sqrt(7),
        "v.skewness@rho": -2 / np.sqrt(3),
        "v.p0@rho": 1,
        "v.p25@rho": 1,
        "v.p25.1@rho": 3,
        "v.median@rho": 3,
        "v.p100@rho": 3,
        "v.min": 1,
        "v.maximum": 3,
        "v.integral": 4,
        "v.weight_integral@rho": 4,
        "v.coverage": 1,
        "v.med": 1,
        "v.p50": 1,
    }
    request = viz.view(camera()).query(*keys)
    restored = viz.View.from_dict(json.loads(json.dumps(request.to_dict())))
    assert request.projections == restored.projections
    for split in (False, True):
        result = viz.scene(slab(split)).observe(restored, batch_size=3)
        for k, expected in keys.items():
            np.testing.assert_allclose(result.image(k).data, expected, rtol=2e-14)
        assert result.image("v.p25.1@rho").units.ratio("km s^-1") == 1
        assert result.image("v.skewness@rho").units.ratio("1") == 1
    path = tmp_path / "maps.h5"
    viz.write_tiles(path, slab(), request)
    np.testing.assert_equal(viz.read_tiles(path).image("v.p25.1@rho").data, 3.0)


@pytest.mark.parametrize(
    "key",
    [
        "v.sum",
        "v.p101",
        "v.p-1",
        "v.abs.mean",
        "v.disp@",
        "v.mean@rho@rho",
        "v.max@rho",
        ".mean",
        "v.percent",
        "v.mean.unknown",
        "v.p50.5.2",
        "v.pnan",
        "v.unknown",
    ],
)
def test_invalid_key(key):
    with pytest.raises(ValueError):
        viz.view(camera()).query(key)


@pytest.mark.parametrize("fallback", [False, True])
def test_continuous_field_and_weight_including_zero_crossing(fallback, monkeypatch):
    if fallback:
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    # v = z, w = max(z,0) on [-1,1]. Normalized CDF on [0,1] is v**2.
    vol = viz.VoronoiVolume([[0, 0, 0]], v=[0.0], w=[0.0]).with_gradients(
        gradients={"v": [[0, 0, 1]], "w": [[0, 0, 1]]}, limit=False
    )
    req = (
        viz.view(camera())
        .query(
            "v.p0@w",
            "v.p25@w",
            "v.p100@w",
            "v.p84.5@w",
            "v.p50",
            "v.rms@w",
            "v.skewness@w",
            "v.dispersion@w",
            "v.peak_depth",
        )
        .percentile("v", 50, weight="w", name="med")
    )
    obs = req.apply(vol, batch_size=2)
    for k, expected in {
        "v.p0@w": 0,
        "v.p25@w": 0.5,
        "v.p100@w": 1,
        "v.p84.5@w": np.sqrt(0.845),
        "v.p50": 0,
        "med": np.sqrt(0.5),
        "v.rms@w": np.sqrt(0.5),
        "v.skewness@w": -2 * np.sqrt(2) / 5,
        "v.dispersion@w": np.sqrt(1 / 18),
        "v.peak_depth": 2,
    }.items():
        np.testing.assert_allclose(obs.image(k).data, expected, atol=2e-14)


def test_distribution_without_support_and_without_variation():
    source = viz.VoronoiVolume([[0, 0, 0]], v=[7], w=[0])
    view = viz.view(camera()).query("v.p84@w", "v.rms@w", "v.skewness", "v.p0")
    a = view.apply(source)
    for k in ("v.p84@w", "v.rms@w", "v.skewness"):
        assert np.isnan(a.image(k).data).all()
    np.testing.assert_equal(a.image("v.p0").data, 7)


def test_native_distribution_inputs():
    from native_helpers import require_native

    require_native()
    from pynbodyext import _native

    f = _native.ray_percentiles
    a = np.ones(3)
    p = np.array([50.0])
    offsets = np.array([0, 3], dtype=np.intp)
    for bad in (np.array([0, 4], dtype=np.intp), np.array([0, 2, 1, 3], dtype=np.intp), offsets.astype(float)):
        with pytest.raises(ValueError):
            f(a, a, a, a, bad, p)
    for bad in (np.array([np.nan]), np.array([101.0]), p.reshape(1, 1)):
        with pytest.raises(ValueError):
            f(a, a, a, a, offsets, bad)
    with pytest.raises(ValueError):
        f(a, a[:-1], a, a, offsets, p)
    np.testing.assert_equal(f(a, a, a, a, offsets, p), [[1.0]])


@pytest.mark.parametrize("bulk", [1e12, 1e16])
def test_shape_ignores_large_affine_bulk_velocity(bulk):
    mesh = viz.VoronoiVolume([[0, 0, 0]], v=[bulk], w=[1.0]).with_gradients(
        gradients={"v": [[0, 0, 1]], "w": [[0, 0, 1]]}, limit=False
    )
    result = viz.view(camera()).skewness("v").rms("v").median("v").query("v.skewness@w").apply(mesh)
    np.testing.assert_allclose(result.image("v_skewness").data, 0, atol=2e-14)
    np.testing.assert_allclose(result.image("v.skewness@w").data, -2 * np.sqrt(2) / 5, atol=2e-14)
    np.testing.assert_allclose(result.image("v_rms").data, bulk, rtol=1e-15)
    np.testing.assert_equal(result.image("v_median").data, bulk)


def test_query_replay_with_real_calculator_and_explicit_key_order():
    import pynbody

    from pynbodyext.calculate import CalculatorBase, InMemoryResultStore
    from pynbodyext.calculate.store.codec import ValueCodec
    from pynbodyext.properties import VoronoiMeasurement

    sim = pynbody.new(gas=2)
    sim["pos"] = SimArray([[0.0, 0.0, -0.5], [0.0, 0.0, 0.5]], "kpc")
    sim["v"] = SimArray([2.0, 6.0], "km s^-1")
    sim["rho"] = SimArray([1.0, 3.0], "Msol kpc^-3")
    request = viz.view(camera()).query("v.p50@rho", "v.disp@rho", "v.p16@rho")
    plan = request(VoronoiMeasurement(("v", "rho")))
    other = viz.view(camera()).query("v.p50@rho", "v.disp@rho", "v.p17@rho")(VoronoiMeasurement(("v", "rho")))
    assert other.signature_key != plan.signature_key
    restored = CalculatorBase.from_key(plan.signature_key)
    assert restored.signature_key == plan.signature_key
    store = InMemoryResultStore(codec=ValueCodec(portable_only=True))
    result = restored(sim, store=store)
    np.testing.assert_allclose(result.image("v.p50@rho").data, 6)
    cached = plan(sim, store=store, reuse=True)
    assert cached.projections == request.projections
    np.testing.assert_allclose(cached.image("v.p16@rho").data, 2)
    np.testing.assert_allclose(plan.image("v.disp@rho")(sim).data, np.sqrt(3))


@pytest.mark.parametrize("fallback", [True, False])
def test_leaf_quantiles_clipped_empty_and_missing(fallback, monkeypatch):
    import pynbody

    from pynbodyext.properties import LeafGrid

    if fallback:
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    sim = pynbody.new(gas=2)
    sim["pos"] = SimArray([[0.5, 0.5, -0.5], [0.5, 0.5, 0.5]], "kpc")
    sim["mass"] = SimArray([1.0, 3.0], "Msol")
    sim["v"] = SimArray([1.0, 3.0], "km s^-1")
    tree = LeafGrid([-1] * 3, [1] * 3, min_depth=1, fields=("v",))(sim)
    cam = viz.Camera([0.5, 0.5, 0], [0, 0, 1], 5, 4, 5, north=[0, 1, 0])
    req = viz.view(cam).query("v.p16@density", "v.p84@density", "v.rms@density", "v.skewness@density")
    obs = viz.scene(tree).observe(req, batch_size=2)
    for name, value in zip(obs.images, (1.0, 3.0, np.sqrt(7), -2 / np.sqrt(3)), strict=True):
        a = obs.image(name).data
        assert np.isfinite(a).sum() == 1
        assert a[2, 2] == pytest.approx(value)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("fallback", [True, False])
def test_limiter_atoms_and_shared_percentile_order(monkeypatch, sign, fallback):
    from pynbodyext.imaging.volume import _distribution

    if fallback:
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    g = viz.VoronoiVolume([[0, 0, 0], [0, 0, -10], [0, 0, 10]], v=[0.0, -1.0, 1.0])
    mesh = g.with_gradients(gradients={"v": [[0.0, 0.0, 2.0]] * 3})
    cam = viz.Camera([0] * 3, [0, 0, sign], 1, 2, (3, 2))
    calls, walks = [], []
    original = _distribution._percentiles
    trace = mesh._trace

    def count(pieces, levels):
        calls.append(levels.tolist())
        return original(pieces, levels)

    def record(*args):
        walks.append(1)
        return trace(*args)

    monkeypatch.setattr(_distribution, "_percentiles", count)
    monkeypatch.setattr(mesh, "_trace", record)
    # Uniform z in [-1,1] with v=clip(2z,-1,1) gives atoms of mass 1/4.
    req = viz.view(cam).query("v.p10", "v.p37.5", "v.p90", "v.median", "v.p50", "v.skewness", "v.rms", "v.mean")
    obs = req.render(viz.TransferFunction().constant(color="gold")).apply(mesh, batch_size=4)
    assert len(walks) == 2 and calls == [[10.0, 37.5, 90.0, 50.0]] * 2
    for name, value in zip(obs.images, (-1.0, -0.5, 1.0, 0.0, 0.0, 0.0, np.sqrt(2 / 3), 0.0), strict=True):
        np.testing.assert_allclose(obs.image(name).data, value, atol=1e-14)


def test_invalid_percentile_and_duplicate_or_empty_keys():
    view = viz.view(camera())
    for value in (True, -1.0, np.inf, np.nan, 100.5, "50"):
        with pytest.raises(ValueError):
            view.percentile("v", value)
    for keys in [(), ("v.p16", "v.p16"), ("v.bad field",), ("v.p16@ ",)]:
        with pytest.raises(ValueError):
            view.query(*keys)
    assert view.projections == ()


@pytest.mark.parametrize("fallback", [True, False])
def test_very_small_quantile_on_linear_ramp(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    mesh = viz.VoronoiVolume([[0, 0, 0]], v=[1.0]).with_gradients(gradients={"v": [[0, 0, 1]]}, limit=False)
    obs = viz.view(camera()).percentile("v", 1e-50, name="tail").apply(mesh)
    np.testing.assert_allclose(obs.image("tail").data, 2.0e-52, atol=0, rtol=1.0e-13)
