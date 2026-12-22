"""Analytic controls for particle and camera distributions on identical samples."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit

from pynbodyext import viz
from pynbodyext.calculate import Bin1D, CalculatorBase, ValueCodec
from pynbodyext.calculate.bins.statistics import bucketed_weighted_percentiles, weighted_percentiles


def particles(x, w):
    gas = pynbody.new(gas=len(x))
    gas["pos"] = SimArray(np.zeros((len(x), 3)), "kpc")
    gas["v"] = SimArray(np.asarray(x, float), "km s^-1")
    gas["w"] = SimArray(np.asarray(w, float), "Msol")
    return gas


def grid(x, w):
    return Bin1D("x", edges=[-1, 1, 2])(particles(x, w))


def test_moments_and_empirical_distribution_share_one_sort(monkeypatch):
    b = grid([1, 3, 8, np.nan], [1, 3, 0, 10])
    keys = ["mean", "disp", "std", "variance", "skewness", "rms", "p25", "p25.1", "med", "p84"]
    names = [f"v.{k}@w" for k in keys] + ["v.min", "v.max"]
    calls = []
    sort = np.lexsort

    def record(*args, **kwargs):
        calls.append(1)
        return sort(*args, **kwargs)

    monkeypatch.setattr(np, "lexsort", record)
    maps = b.query(*names, method="inverted_cdf")
    assert list(maps) == names
    assert len(calls) == 1
    expected = [2.5, np.sqrt(0.75), np.sqrt(0.75), 0.75, -2 / np.sqrt(3), np.sqrt(7), 1, 3, 3, 3, 1, 8]
    for k, val in zip(names, expected, strict=True):
        np.testing.assert_allclose(maps[k], [val, np.nan])
    assert maps["v.variance@w"].units == Unit("km^2 s^-2")
    assert maps["v.skewness@w"].units == Unit("1")
    assert b["v.p50@w"][0] == 2
    assert b.stat("v", "median", weight="w", method="inverted_cdf")[0] == 3
    assert b["v.icdf25.1@w"][0] == 3


def test_method_is_a_portable_measurement_choice():
    plan = Bin1D("x", edges=[-1, 1]).with_active(["v.p50@w", "v.icdf50@w"])
    run = CalculatorBase.from_key(plan.signature_key)(particles([1, 3], [1, 3]))
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(run))
    assert saved["v.p50@w"][0] == 2
    assert saved["v.icdf50@w"][0] == 3
    assert plan.signature_key != Bin1D("x", edges=[-1, 1]).with_active(["v.p50@w"]).signature_key


@pytest.mark.parametrize("scale", [1.0, 0.007, 1e308, 1e-300])
def test_inverse_discrete_jumps_and_subdivision(scale):
    for n in (1, 2):
        b = grid(np.repeat([1, 3], n), np.full(2 * n, scale / n))
        np.testing.assert_allclose(b["v.icdf50@w"], [1, np.nan])
        assert b["v.icdf50.00000000000001@w"][0] == 3
        assert b["v.mean@w"][0] == pytest.approx(2)
        assert b["v.disp@w"][0] == pytest.approx(1)


@pytest.mark.parametrize("stat", ["mean", "disp", "p50", "icdf50", "rms", "skewness"])
def test_normalized_queries_require_nonnegative_input(stat):
    with pytest.raises(ValueError, match="nonnegative"):
        grid([1, 3], [2, -1])[f"v.{stat}@w"]


@pytest.mark.parametrize("w", [[1e20, 1, 1], [1, 1, 1e-20], [1e308] * 3])
def test_endpoints_survive_weight_cancellation(w):
    b = grid([1, 3, 5], w)
    for q, expected in ((0, 1), (100, 5)):
        assert b[f"v.p{q}@w"][0] == expected
        assert weighted_percentiles([1, 3, 5], w, q) == expected
        assert bucketed_weighted_percentiles([1, 3, 5], w, q, sample_of=[0] * 3, samples=1)[0] == expected
    if w[0] >= 1e20:
        assert b["v.p50@w"][0] == 3
        assert weighted_percentiles([1, 3, 5], w, 50) == 3


def test_subdivision_preserves_mass_at_a_jump():
    # A ten-way split should not push a half-mass jump past the lower atom.
    b = grid([1] + [3] * 10, [1] + [0.1] * 10)
    assert b["v.icdf50@w"][0] == 1
    assert b["v.icdf50.00000000000001@w"][0] == 3


def test_empty_weight_and_finite_support():
    b = grid([1, np.nan, 3, 5], [1, 3, np.nan, 0])
    for stat, val in [("mean", 1), ("p50", 1), ("rms", 1), ("disp", 0), ("icdf50", 1)]:
        np.testing.assert_allclose(b[f"v.{stat}@w"], [val, np.nan])
    assert np.isnan(b["v.skewness@w"]).all()
    with pytest.raises(ValueError):
        b.stat("v", "mean", method="inverted_cdf")
    with pytest.raises(ValueError):
        b.stat("v", "median", method="unknown")
    with pytest.raises(ValueError):
        b["v.min@w"]


@pytest.mark.parametrize("first", ["single", "batch", "explicit"])
@pytest.mark.parametrize("token", ["p50", "abs.median"])
def test_percentile_support_is_independent_of_query_order(first, token):
    # A missing weight inside the grid and a finite negative outside contribute nothing.
    gas = particles([1, 99, 3, 7], [1, -np.inf, 1, -4])
    gas["x"][-1] = 3
    b = Bin1D("x", edges=[-1, 1])(gas)
    key = f"v.{token}@w"
    *steps, statistic = token.split(".")
    requests = {
        "single": lambda: b[key],
        "batch": lambda: b.query(key, "v.mean@w")[key],
        "explicit": lambda: b.stat("v", statistic, weight="w", transforms=steps),
    }
    column = requests[first]()
    assert column.item() == 2
    assert all(request() is column for request in requests.values())


def test_missing_weight_does_not_hide_a_finite_negative_weight():
    b = grid([1, 2, 3], [1, -np.inf, -1])
    with pytest.raises(ValueError, match="nonnegative"):
        b["v.median@w"]
    with pytest.raises(ValueError, match="nonnegative"):
        b.query("v.p50@w", "v.mean@w")


def test_finite_support_and_large_values_match_between_paths():
    for stat, expected in (("mean", 2), ("p50", 2), ("icdf50", 1), ("disp", 1)):
        b = grid([1, 2, 3], [1, -np.inf, 1])
        key = f"v.{stat}@w"
        np.testing.assert_allclose(b.query(key)[key], [expected, np.nan])
    with np.errstate(over="raise", invalid="raise"):
        b = grid([-1e308, 1e308], [1, 1])
        assert b["v.p50"][0] == 0
        assert b.query("v.mean", "v.disp")["v.disp"][0] == 1e308
    bad = viz.VoronoiVolume([[0, 0, -0.5], [0, 0, 0.5]], v=[1, 2], w=[1, -np.inf])
    camera = viz.Camera([0] * 3, [0, 0, 1], 1, 2, 1)
    assert bad.project(camera, field="v", weight_field="w", statistic="mean").data.item() == 1


def test_project_and_view_share_operation_validation():
    cam = viz.Camera([0] * 3, [0, 0, 1], 1, 2, 1)
    gas = particles([1, 3], [1, 3])
    gas["pos"][:, 2] = [-0.5, 0.5]
    mesh = viz.VoronoiVolume(gas["pos"], v=gas["v"], w=gas["w"])
    cart = viz.grid(
        {"v": gas["v"].reshape(1, 1, 2), "w": gas["w"].reshape(1, 1, 2)}, edges=([-1, 1], [-1, 1], [-1, 0, 1])
    )
    for volume in (mesh, cart):
        for stat, expected in (("median", 3), ("disp", np.sqrt(0.75)), ("p25.1", 3), ("rms", np.sqrt(7))):
            img = volume.project(cam, field="v", weight_field="w", statistic=stat)
            np.testing.assert_allclose(img.data, expected)
        for stat in ("coverage", "integral", "max"):
            with pytest.raises(ValueError, match="weight"):
                volume.project(cam, field="v", weight_field="w", statistic=stat)
    bad = viz.VoronoiVolume(gas["pos"], v=gas["v"], w=[1, -1])
    with pytest.raises(ValueError, match="nonnegative"):
        viz.view(cam).query("v.p50@w").apply(bad)
    with pytest.raises(ValueError, match="nonnegative"):
        bad.project(cam, field="v", weight_field="w", statistic="mean")
