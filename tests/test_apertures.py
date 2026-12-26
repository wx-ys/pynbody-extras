"""Circular apertures on gas projection grids in bin order."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import GasAperture, GasProjection, gas_aperture


def maps(x=(0, 1, 4), y=(0, 2)):
    area = np.outer(np.diff(x), np.diff(y))
    return {
        "x_edges": SimArray(x, "kpc"),
        "y_edges": SimArray(y, "kpc"),
        "pixel_area": SimArray(area, "kpc^2"),
        "compton_y": SimArray(np.ones_like(area), "1"),
    }


def test_nonuniform_grid_different_peak_and_integrated_centroid():
    grid = maps()
    grid["xray_luminosity"] = SimArray([[4.0], [6.0]], "erg s^-1")
    grid["ksz_delta_t_over_t"] = SimArray([[-3.0], [1.0]], "1")
    d = gas_aperture(grid, "10 kpc", center=(1, 1), r500="2000 pc")
    assert d["covered_area"] == 8
    assert d["coverage"] == pytest.approx(8 / (100 * np.pi))
    x = d["xray"]
    assert x["integral"].in_units("erg s^-1") == 10
    np.testing.assert_array_equal(x["peak"], [0.5, 1])
    np.testing.assert_allclose(x["centroid"], [1.7, 1])
    assert x["centroid_offset"] == pytest.approx(0.7)
    assert x["peak_offset_r500"] == pytest.approx(0.25)
    assert d["thermal_sz"]["integral"].in_units("kpc^2") == 8
    k = d["kinetic_sz"]
    assert k["integral"] == 0
    np.testing.assert_allclose(k["centroid"], [1.5, 1])
    np.testing.assert_allclose(k["peak"], [0.5, 1])


@pytest.mark.parametrize("split", [False, True])
def test_quarter_circle_fraction_and_first_moment(split):
    g = maps([0, 0.1, 0.57, 0.88, 1.2] if split else [0, 2], [0, 0.3, 1, 2] if split else [0, 3])
    g["xray_luminosity"] = SimArray(np.asarray(g["pixel_area"]) * 2, "W")
    d = gas_aperture(g, 1)
    assert d["covered_area"] == pytest.approx(np.pi / 4, rel=2e-14)
    assert d["coverage"] == pytest.approx(0.25, rel=2e-14)
    np.testing.assert_allclose(d["xray"]["integral"].in_units("W"), np.pi / 2, rtol=2e-14)
    np.testing.assert_allclose(d["thermal_sz"]["centroid"], [4 / (3 * np.pi)] * 2, rtol=2e-14)


def test_half_circle_and_shifted_full_disk():
    g = maps([-2, 1, 5], [-4, 5])
    d = gas_aperture(g, "2 kpc", center=(1, 0), mask=np.array([[True], [False]]))
    assert d["coverage"] == pytest.approx(0.5)
    np.testing.assert_allclose(d["thermal_sz"]["centroid"], [1 - 8 / (3 * np.pi), 0], atol=2e-15)
    whole = gas_aperture(g, "2 kpc", center=SimArray([1000, 0], "pc"))
    np.testing.assert_allclose(whole["thermal_sz"]["centroid"], [1, 0], atol=2e-15)
    assert whole["coverage"] == pytest.approx(1)


def test_missing_coverage_differs_from_zero_and_cancellation_is_precise():
    g = maps([0, 1, 2, 3], [0, 1])
    g["ksz_delta_t_over_t"] = SimArray([[1e16], [1], [-1e16]], "1")
    g["compton_y"][:] = 0
    d = gas_aperture(g, 5)
    assert d["kinetic_sz"]["integral"] == 1
    assert d["thermal_sz"]["integral"] == 0
    assert np.isnan(d["thermal_sz"]["peak"]).all()
    absent = gas_aperture(g, 1, center=(-5, 0))
    assert absent["coverage"] == 0
    assert np.isnan(absent["thermal_sz"]["integral"])


@pytest.mark.parametrize(
    "kwargs",
    [{"radius": 0}, {"radius": 1, "center": (0,)}, {"radius": 1, "r500": -1}, {"radius": 1, "mask": [True, False]}],
)
def test_geometry_validation(kwargs):
    with pytest.raises(ValueError):
        gas_aperture(maps(), **kwargs)


def test_invalid_values_and_missing_mask():
    g = maps()
    g["compton_y"] = SimArray([[np.nan], [1.0]], "1")
    with pytest.raises(ValueError):
        gas_aperture(g, 10)
    observed = np.array([[False], [True]])
    assert gas_aperture(g, 10, mask=observed)["covered_area"] == 6
    g["pixel_area"][0] = 55
    with pytest.raises(ValueError, match="pixel_area"):
        gas_aperture(g, 10, mask=observed)


def test_projection_and_postprocessing_replay():
    s = pynbody.new(gas=1)
    s["pos"].units = "kpc"
    s["pos"][:] = [0.1, 0.1, 0]
    s["mass"].units = "g"
    s["mass"][:] = 2
    s["rho"] = SimArray([1.0], "g cm^-3")
    s["power"] = SimArray([3.0], "erg cm^-3 s^-1")
    projection = GasProjection(Bin1D("x", edges=[0, 1]) @ Bin1D("y", edges=[0, 1]), sz=False, emissivity_field="power")
    node = GasAperture(source=projection, radius="1 kpc", r500=2)
    calc = CalculatorBase.from_key(node.signature_key)
    codec = ValueCodec(portable_only=True)
    d = codec.decode(codec.encode(calc(s)))
    assert d["xray"]["integral"] == pytest.approx(6 * np.pi / 4)
    assert "thermal_sz" not in d
