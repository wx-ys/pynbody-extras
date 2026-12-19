"""Stellar growth curves, integrated colours and isophotal geometry."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties.photometry import StellarPhotometry, isophote_shape


@pytest.fixture
def stars():
    s = pynbody.new(star=5, gas=1)
    s["pos"].units = "kpc"
    s["mass"].units = "Msol"
    s.star["x"][:] = [3, -1, 4, 1, 2]
    s.star["z"][:] = [0, 0, 0, 0, 3]
    s.star["mass"][:] = [1, 1, 7, 0, 1]
    s.star["blue"] = SimArray([3.0, 1.0, 2.0, 1.0, 3.0], "W")
    s.star["red"] = SimArray([1.0, 1.0, 1.0, 1.0, 1.0], "W").in_units("erg s^-1")
    return s


def test_discrete_growth_curve_ties_zero_points_and_replay(stars):
    calc = StellarPhotometry(("blue", "red"), [0, "2 kpc", 4, 5], zero_points=(1, 0)).filter(FamilyFilter("star"))
    replay = CalculatorBase.from_key(calc.signature_key)
    codec = ValueCodec(portable_only=True)
    d = codec.decode(codec.encode(replay(stars)))
    assert tuple(d["fields"]) == ("blue", "red")
    np.testing.assert_array_equal(d["r20"], [1, 1])
    np.testing.assert_allclose(d["r20"].in_units("pc"), [1000, 1000], rtol=2e-16)
    np.testing.assert_array_equal(d["r50"], [2, 2])
    np.testing.assert_array_equal(d["r80"], [3, 3])
    np.testing.assert_allclose(d["concentration"], 5 * np.log10(3))
    assert d["half_mass_radius"] == 4
    np.testing.assert_array_equal(d["half_light_to_mass"], [0.5, 0.5])
    np.testing.assert_array_equal(d["count"], [2, 2, 1])
    np.testing.assert_allclose(d["color"], [1 - 2.5 * np.log10([1, 3, 2])])
    np.testing.assert_allclose(d["magnitude"][0], 1 - 2.5 * np.log10([2, 6, 2]))


def test_magnitudes_dynamic_range_and_spherical_selection(stars):
    s = stars.star
    s["band1"] = np.array([2000.0, -1000, 2000, -1000, 2000])
    s["band2"] = np.array([2002.0, -999, 2002, -999, 2002])
    d = StellarPhotometry(("band1", "band2"), [0, 2, 3, 4], projected=False, magnitudes=True)(s)
    np.testing.assert_array_equal(d["count"], [2, 0, 3])
    np.testing.assert_allclose(d["color"], [[-1, np.nan, -2]])
    np.testing.assert_allclose(d["magnitude"][0], [-1000 - 2.5 * np.log10(2), np.nan, 2000 - 2.5 * np.log10(3)])
    np.testing.assert_array_equal(d["r80"], [1, 1])
    assert StellarPhotometry(("blue",), [0, 2], projected=False)(s)["r50"][0] == 3


def test_equal_light_fractions_are_invariant_to_luminosity_scale(stars):
    s = stars.star
    s["x"][:] = np.arange(1, 6)
    s["flux"] = np.full(5, 0.3)
    d = StellarPhotometry(("flux",), [0, 6])(s)
    np.testing.assert_array_equal([d[key][0] for key in ("r20", "r50", "r80")], [1, 3, 4])


def test_zero_mass_light_empty_and_central_particles(stars):
    s = stars.star
    s["mass"][:] = 0
    s["pos"][:] = 0
    s["red"][:] = 0
    calc = StellarPhotometry(("blue", "red"), [0, 1])
    d = calc(s)
    np.testing.assert_equal(np.asarray(d["r50"]), [0, np.nan])
    for field in ("half_light_to_mass", "color", "concentration"):
        assert np.isnan(d[field]).all()
    with pytest.warns(UserWarning, match="no particles"):
        empty = calc(s[:0])
    assert np.isnan(empty["r20"]).all()
    assert empty["count"].sum() == 0


def test_ambiguous_inputs_fail(stars):
    calc = StellarPhotometry(("blue", "red"), [0, 1])
    with pytest.raises(ValueError, match="star"):
        calc(stars)
    stars.star["red"].units = "km"
    with pytest.raises(units.UnitsException):
        calc(stars.star)
    stars.star["blue"][0] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        calc(stars.star)


@pytest.mark.parametrize(
    "fields,kwargs",
    [
        ("blue", {}),
        ((), {}),
        (("a", "a"), {}),
        (("a",), {"zero_points": (1, 2)}),
        (("a",), {"magnitudes": True, "zero_points": (1,)}),
    ],
)
def test_invalid_configuration(fields, kwargs):
    with pytest.raises(ValueError):
        StellarPhotometry(fields, [0, 1], **kwargs)


def test_isophote_band_nonuniform_grid_and_finite_pixel_moments():
    d = np.array([[1.0, 1.0, np.nan], [2.0, 0.0, 0.0]])
    edges = {"x_edges": [1, 2, 5, 7], "y_edges": [-1, 1, 4]}
    band = isophote_shape(d, 1, upper=2, **edges)
    assert band["area"] == 8
    np.testing.assert_allclose(band["centroid"], [3, 0])
    assert band["ellipticity"] == pytest.approx(0.5)
    assert band["pa_deg"] == 0
    assert isophote_shape(d, 1, **edges)["area"] == 11
    assert np.isnan(isophote_shape(d, 3)["axis_ratio"])
    assert np.isnan(isophote_shape(np.ones((3, 3)), 1)["pa_deg"])


def test_isophote_units_and_rejection():
    shape = isophote_shape(
        SimArray([[1.0]], "W"), "1e6 erg s^-1", x_edges=SimArray([1, 3], "kpc"), y_edges=SimArray([0, 1000], "pc")
    )
    np.testing.assert_allclose(shape["area"].in_units("kpc^2"), 2)
    assert shape["axis_ratio"] == pytest.approx(0.5)
    for kwargs in ({"upper": 0}, {"x_edges": [1, 0]}, {"y_edges": [0, 1, 2]}):
        with pytest.raises(ValueError):
            isophote_shape([[1]], 0, **kwargs)


def test_real_stellar_view_matches_direct_weight_order(subfind):
    stars = subfind.halos()[0].star
    d = StellarPhotometry(("mass",), [0, 1e8])(stars)
    r = np.hypot(*np.asarray(stars["pos"], dtype=float).T[:2]) * stars["pos"].units.ratio(
        "kpc", **stars.conversion_context()
    )
    m = np.asarray(stars["mass"], dtype=float)
    expected = np.repeat(r[0], 3)
    for j, fraction in enumerate((0.2, 0.5, 0.8)):
        for radius in np.unique(r):
            if m[r <= radius].sum() >= fraction * m.sum():
                expected[j] = radius
                break
    np.testing.assert_allclose([d[key][0] for key in ("r20", "r50", "r80")], expected, rtol=2e-14)
    assert d["half_light_to_mass"][0] == 1
