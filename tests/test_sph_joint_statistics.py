"""A single set of positive kernel samples defines every normalized SPH statistic."""

from unittest.mock import patch

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins._sph import scatter as _sph_scatter
from pynbodyext.calculate.bins import sph_render
from pynbodyext.calculate.store.codec import ValueCodec


def particles(values, weights, *, h=0.4, x=0.0):
    sim = pynbody.new(gas=len(values))
    sim["pos"] = SimArray(np.zeros((len(values), 3)), "kpc")
    sim["pos"][:, 0] = x
    sim["smooth"] = SimArray(np.full(len(values), h), "kpc")
    sim["tracer"] = SimArray(values, "km s^-1")
    sim["wt"] = SimArray(weights, "Msol")
    return sim


def grid(sim, nx=3):
    return (Bin1D("x", -nx / 2, nx / 2, nx) @ Bin1D("y", -1.5, 1.5, 3))(sim)


@pytest.mark.parametrize("numpy_only", [False, True])
@pytest.mark.parametrize("volume", [False, True])
def test_cell_centres_inside_the_kernel_have_identical_support(monkeypatch, numpy_only, volume):
    if numpy_only:
        monkeypatch.setattr(_sph_scatter, "native_pair_builder", lambda: None)
    sim = particles([2.0], [1.0], h=0.2 if volume else 0.7)
    xy = Bin1D("x", -1.5, 1.5, 3) @ Bin1D("y", -1.5, 1.5, 3)
    if volume:
        xy = xy @ Bin1D("z", -0.55, 0.55, 11)
    view = xy(sim).sph_render
    support = np.asarray(view["count"]) > 0
    assert support.sum() == (7 if volume else 5)
    for key in ("sum", "mean", "rms", "disp", "p50"):
        values = np.asarray(view[f"tracer.{key}@wt"])
        np.testing.assert_array_equal(values > 0 if key == "sum" else np.isfinite(values), support)


def test_coarse_projection_moments_share_both_neighbours():
    sim = particles([1.0, 5.0], [1.0, 1.0], x=[0.01, -0.01])
    view = grid(sim, nx=4).sph_render
    mean, rms, disp = (np.asarray(view[f"tracer.{key}@wt"])[1:3, 1] for key in ("mean", "rms", "disp"))
    assert np.all((mean > 1) & (mean < 5))
    np.testing.assert_allclose(rms**2, mean**2 + disp**2, rtol=1e-13)


@pytest.mark.parametrize("scale", [1.0, 1.0e308, 1.0e-300])
def test_zero_support_and_signed_totals(scale):
    sim = particles([0.01, 0.03], [scale, -scale])
    view = grid(sim).sph_render
    expected = np.asarray(view["count"]) * (-0.01 * scale)
    np.testing.assert_allclose(view["tracer.sum@wt"], expected)
    with pytest.raises(ValueError, match="nonnegative"):
        view["tracer.mean@wt"]
    sim["wt"][:] = 0
    zero = grid(sim).sph_render
    answers = zero.query("tracer.mean@wt", "tracer.p16@wt", "tracer.icdf84@wt", "tracer.disp@wt")
    assert all(np.isnan(np.asarray(answer)).all() for answer in answers.values())
    assert np.all(np.asarray(zero["tracer.sum@wt"]) == 0)


def test_nonfinite_weights_are_removed_before_numpy_kernel_multiplication(monkeypatch):
    monkeypatch.setattr(_sph_scatter, "native_pair_builder", lambda: None)
    view = grid(particles([1.0, 3.0], [1.0, np.inf])).sph_render
    with np.errstate(invalid="raise"):
        assert view["tracer.mean@wt"][1, 1] == pytest.approx(1)


def test_geometry_uses_grid_lengths_and_scales_weights_safely():
    sim = particles([50.0, 100.0], [1e5, 1e5], h=1.0, x=[0.4, -0.4])
    sim.properties["boxsize"] = SimArray(3.0, "kpc")
    original = grid(sim).sph_render
    keys = ["count", "tracer.mean@wt", "tracer.rms@wt", "tracer.disp@wt", "tracer.p16@wt"]
    expected = {key: original[key] for key in keys}
    sim["smooth"].convert_units("pc")
    sim.properties["boxsize"].convert_units("pc")
    sim["wt"].convert_units("g")
    converted = grid(sim).sph_render
    for key in keys:
        np.testing.assert_allclose(converted[key], expected[key], rtol=1e-12)
    assert converted(smooth_floor=SimArray(1000.0, "pc")) is converted(smooth_floor=1.0)


def test_unit_change_alone_does_not_overflow_weighted_moments():
    sim = particles([50.0, 100.0], [1e5, 1e5], h=1.0)
    sim["wt"].convert_units("g")
    view = grid(sim).sph_render
    assert view["tracer.mean@wt"][1, 1] == pytest.approx(75)
    assert view["tracer.rms@wt"][1, 1] == pytest.approx(np.sqrt(6250))


@pytest.mark.parametrize("missing", ["value", "weight"])
def test_effective_mask_applies_to_both_numerator_and_denominator(missing):
    sim = particles([1.0, np.nan if missing == "value" else 3.0], [1.0, np.nan if missing == "weight" else 3.0])
    view = grid(sim).sph_render
    for key, expected in (("mean", 1), ("rms", 1), ("disp", 0), ("p50", 1)):
        assert view[f"tracer.{key}@wt"][1, 1] == pytest.approx(expected)


@pytest.mark.parametrize("token", ["mean", "rms", "disp", "median", "p16"])
def test_negative_normalized_weights_are_rejected(token):
    view = grid(particles([1.0, 3.0], [2.0, -1.0])).sph_render
    with pytest.raises(ValueError, match="nonnegative"):
        view[f"tracer.{token}@wt"]


def test_grouped_queries_share_one_slab_and_keep_their_names_and_units():
    sim = particles([-1.0, 3.0], [1.0, 3.0])
    bins = grid(sim)
    view = bins.sph_render
    tokens = ("mean", "disp", "std", "rms", "variance", "skewness", "p16", "p50", "p84", "med")
    keys = [f"tracer.abs.{token}@wt" for token in tokens]
    with patch.object(sph_render, "pairs_for_slab", wraps=sph_render.pairs_for_slab) as scatter:
        result = view.query(*keys)
        assert list(result) == keys
        for key in keys:
            assert result[key] is view[key]
            assert result[key].name == key
        for token in ("median", "p050", "P50.0", "p50.00"):
            key = f"tracer.abs.{token}@wt"
            assert view[key].name == key
        assert scatter.call_count == 1
    assert result[keys[4]].units == Unit("km^2 s^-2")
    assert result[keys[4]][1, 1] == pytest.approx(0.75)
    assert result[keys[5]][1, 1] == pytest.approx(-2 / np.sqrt(3))
    assert view["tracer.abs.min"][1, 1] == pytest.approx(1)
    assert view["tracer.abs.max"][1, 1] == pytest.approx(3)
    with pytest.raises(ValueError, match="weight"):
        view["tracer.min@wt"]


def test_explicit_inverse_method_preserves_legacy_and_archive_identity():
    bins = grid(particles([1.0, 3.0], [1.0, 3.0]))
    view = bins.sph_render
    inverse = view.stat("tracer", "median", weight="wt", method="inverted_cdf")
    assert inverse is view["tracer.icdf50@wt"]
    assert inverse[1, 1] == pytest.approx(3)
    assert view["tracer.median@wt"][1, 1] == pytest.approx(2)
    codec = ValueCodec(portable_only=True)
    (saved,) = codec.decode(codec.encode(bins)).subsets.values()
    assert saved["tracer.icdf50@wt"][1, 1] == pytest.approx(3)
    assert saved["tracer.median@wt"][1, 1] == pytest.approx(2)
    assert saved["tracer.icdf50@wt"].provenance["method"] == "inverted_cdf"
    assert saved["tracer.median@wt"].provenance["method"] == "legacy"
    assert saved["tracer.median@wt"].provenance["percentile"] == 50


def test_method_override_reuses_icdf_and_keeps_other_query_names():
    view = grid(particles([1.0, 3.0], [1.0, 3.0])).sph_render
    legacy = view["tracer.median@wt"]
    keys = ["tracer.median@wt", "tracer.p50@wt", "tracer.mean@wt", "wt.density", "count"]
    answers = view.query(*keys, method="inverted_cdf")
    assert list(answers) == keys
    assert answers[keys[0]] is answers[keys[1]] is view["tracer.icdf50@wt"]
    assert answers[keys[0]][1, 1] == pytest.approx(3)
    assert view[keys[0]] is legacy
    assert legacy[1, 1] == pytest.approx(2)
    for name in keys[2:]:
        assert answers[name] is view[name]
    with pytest.raises(ValueError, match="method"):
        view.query("tracer.median", method="invalid")


@pytest.mark.parametrize("numpy_only", [False, True])
def test_extreme_weight_scale_can_vary_between_neighbourhoods(numpy_only, monkeypatch):
    if numpy_only:
        monkeypatch.setattr(_sph_scatter, "native_pair_builder", lambda: None)
    view = grid(
        particles([1.0, 3.0, -2.0, 2.0], [1.0e308, 1.0e308, 1.0e-300, 1.0e-300], x=[-1.0, -1.0, 1.0, 1.0])
    ).sph_render
    maps = view.query("tracer.mean@wt", "tracer.disp@wt", "tracer.icdf50@wt")
    for column, expected in zip(maps.values(), ([2, 0], [1, 2], [1, -2]), strict=True):
        np.testing.assert_allclose(np.asarray(column)[[0, 2], 1], expected)


def test_explicit_field_name_cannot_overwrite_a_transform():
    sim = particles([-1.0, 3.0], [1.0, 3.0])
    sim["tracer.abs"] = SimArray([100.0, 200.0], "km s^-1")
    bins = grid(sim)
    view = bins.sph_render
    literal = view.stat("tracer.abs", "mean")
    transformed = view["tracer.abs.mean"]
    assert literal.name != transformed.name
    codec = ValueCodec(portable_only=True)
    (saved,) = codec.decode(codec.encode(bins)).subsets.values()
    assert saved[literal.name][1, 1] == pytest.approx(150)
    assert saved["tracer.abs.mean"][1, 1] == pytest.approx(2)


def test_pynbody_comparison_has_its_own_cache_and_saved_subset():
    bins = grid(particles([1.0, 5.0], [1.0, 1.0], x=[0.01, -0.01]), nx=4)
    shared = bins.sph_render
    upstream = shared(sampling="pynbody")
    assert upstream(sampling="center") is shared
    assert upstream["tracer.mean"][1, 1] == pytest.approx(5)
    assert shared["tracer.mean"][1, 1] < 5
    with pytest.raises(ValueError, match="pynbody"):
        upstream["tracer.disp"]
    with pytest.raises(ValueError, match="sampling"):
        shared(sampling="unknown")
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(bins))
    assert len(saved.subsets) == 2
    for label, subset in saved.subsets.items():
        view = upstream if "sampling=pynbody" in label else shared
        np.testing.assert_allclose(subset["tracer.mean"], view["tracer.mean"])


@pytest.mark.parametrize("bad", [np.nan, -0.1, np.inf, np.ma.masked])
def test_invalid_smoothing_floors_are_rejected_before_caching(bad):
    view = grid(particles([2.0], [1.0])).sph_render
    with pytest.raises(ValueError, match="smooth_floor"):
        view(smooth_floor=bad)
