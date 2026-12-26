"""Independent absorption integrals, nonuniform bins and path completeness."""

import math

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import (
    Sightline,
    SightlineAbsorption,
    absorption_line,
    column_density_distribution,
    sightline_absorption,
)


def test_observed_equivalent_width_and_percentiles_use_physical_channel_widths():
    # Depth areas are 0.5, 0, 1.5 Angstrom across the three observed bins.
    edges = SimArray([1998, 1999, 2001, 2004], "1e-8 cm")
    out = absorption_line(edges, [0.5, 1, 0.5], rest_wavelength=1000, redshift=1)
    assert float(out["observed_ew"].in_units("nm")) == pytest.approx(0.2)
    assert float(out["rest_ew"].in_units("nm")) == pytest.approx(0.1)
    v = 299792.458 / 2000
    np.testing.assert_allclose(out["velocity_percentiles"], np.array([-1.8, 2, 3.8]) * v, rtol=1e-14)
    assert float(out["dv90"].in_units("km s^-1")) == pytest.approx(5.6 * v, rel=1e-14)


def test_faint_lines_still_contribute_and_saturated_flux_needs_a_weight_choice():
    thin = absorption_line([2, 3, 5], optical_depth=[1e-20, 2e-20], rest_wavelength=3)
    assert float(thin["rest_ew"]) == pytest.approx(5e-20, rel=2e-15, abs=0)
    blank = absorption_line([2, 3], [1], rest_wavelength=3)
    assert float(blank["rest_ew"]) == 0 and np.isnan(blank["dv90"])
    saturated = absorption_line([2, 3], [0], rest_wavelength=3)
    assert float(saturated["rest_ew"]) == 1
    with pytest.raises(ValueError, match="saturated"):
        absorption_line([2, 3], [0], rest_wavelength=3, weight="optical_depth")


def test_tau_and_absorption_weighting_have_distinct_velocities():
    tau = np.array([4, 1])
    kwargs = {"rest_wavelength": 1000, "weight": "optical_depth"}
    out = absorption_line([999, 1000, 1004], optical_depth=tau, **kwargs)
    other = absorption_line([999, 1000, 1004], np.exp(-tau), **kwargs)
    np.testing.assert_allclose(out["velocity_percentiles"], [-0.9 * 299.792458, 0, 3.6 * 299.792458], atol=1e-12)
    np.testing.assert_allclose(out["velocity_percentiles"], other["velocity_percentiles"], atol=1e-12)
    depth = absorption_line([999, 1000, 1004], optical_depth=tau, rest_wavelength=1000)
    assert depth["velocity_percentiles"][1] > 0
    assert float(depth["rest_ew"]) == pytest.approx(-math.expm1(-4) - 4 * math.expm1(-1))


def test_channel_column_conservation_after_replay():
    sim = pynbody.new(gas=2)
    sim["pos"].units, sim["mass"].units, sim["vel"].units = "pc", "Msol", "km s^-1"
    sim["vel"][:, 2] = [-2, 3]
    sim["mass"][:] = 1
    sim["smooth"] = SimArray([1, 1], "pc")
    sim["rho"] = SimArray([1, 1], "Msol pc^-3")
    sim["ion"] = SimArray([1e-5, 3e-5], "cm^-3")
    ray = Sightline([0, 0, -0.01], [0, 0, 0.01], "ion", velocity_edges=[-4, 0, 8])
    line = SightlineAbsorption(source=ray, rest_wavelength=1200, integrated_cross_section=1e-13, redshift=2)
    codec = ValueCodec(portable_only=True)
    measured = codec.decode(codec.encode(CalculatorBase.from_key(line.signature_key)(sim)))
    col = ray(sim)
    vwidth = np.array([4, 8])
    tau = np.asarray(col["velocity_column"]) * 1e-13 / vwidth
    np.testing.assert_allclose(measured["optical_depth"], tau, rtol=2e-14)
    assert float(measured["rest_ew"]) == pytest.approx(np.dot(-np.expm1(-tau), vwidth) * 1200 / 299792.458, rel=1e-14)
    assert float(measured["observed_ew"]) == pytest.approx(float(measured["rest_ew"]) * 3)
    assert np.dot(measured["optical_depth"], vwidth) == pytest.approx(float(col["column_density"]) * 1e-13)
    direct = sightline_absorption(
        col, rest_wavelength=SimArray(120, "nm"), integrated_cross_section=SimArray(1e-14, "m^2 m s^-1")
    )
    np.testing.assert_allclose(direct["rest_ew"], measured["rest_ew"], rtol=1e-14)


def test_strong_absorber_preserves_transmission_far_below_machine_epsilon():
    line = sightline_absorption(
        {"velocity_column": [60.0], "velocity_edges": [0.0, 1.0]}, rest_wavelength=1100, integrated_cross_section=1
    )
    assert float(line["normalized_flux"][0]) == pytest.approx(math.exp(-60), abs=0, rel=1e-14)
    assert float(line["dv90"]) == pytest.approx(0.9)


def test_cddf_uses_linear_column_widths_and_paths_of_observed_sightlines():
    n = SimArray([[0, 1, 3], [9, 12, np.nan]], "1e14 cm^-2")
    out = column_density_distribution(n, [1e14, 3e14, 9e14], delta_x=[[1, 2, 3], [4, 5, np.nan]])
    np.testing.assert_array_equal(out["counts"], [1, 2])
    assert out["path"] == 15 and out["observed"] == 5 and out["missing"] == 1
    np.testing.assert_allclose(out["density"].in_units("cm^2"), [1 / (15 * 2e14), 2 / (15 * 6e14)], atol=0, rtol=2e-15)
    assert np.dot(out["density"], np.diff(out["edges"])) * 15 == pytest.approx(3)
    masked = np.ma.array([0, 1, 1, 2], mask=[False, True, True, False])
    result = column_density_distribution(masked, [1, 2], delta_x=0.5)
    assert result["path"] == 1 and result["density"][0] == 1
    assert np.isnan(column_density_distribution([np.nan], [1, 2], delta_x=1)["density"][0])


def test_bad_weight_and_missing_spectrum_are_rejected_independently():
    with pytest.raises(ValueError, match="exactly one of flux or optical_depth"):
        absorption_line([1, 2], rest_wavelength=2)
    with pytest.raises(ValueError, match="weight must"):
        absorption_line([1, 2], [1], rest_wavelength=2, weight="bad")


@pytest.mark.parametrize(
    "call",
    [
        lambda: absorption_line([1, 2], [1], rest_wavelength=0),
        lambda: absorption_line([1, 2], [1], rest_wavelength=2, redshift=-1),
        lambda: absorption_line([1, 2], [1.1], rest_wavelength=2),
        lambda: absorption_line([1, 2], [np.nan], rest_wavelength=2),
        lambda: absorption_line([1, 2], [1], optical_depth=[0], rest_wavelength=2),
        lambda: absorption_line([1, 2], optical_depth=[-1], rest_wavelength=2),
        lambda: absorption_line([1, 2], optical_depth=[1, 2], rest_wavelength=2),
        lambda: absorption_line([1, 1], optical_depth=[1], rest_wavelength=2),
        lambda: column_density_distribution([1, 2], [1, 2], delta_x=0),
        lambda: column_density_distribution([1, 2], [1, 2], delta_x=[1]),
        lambda: column_density_distribution([1, 2], [1, 2], delta_x=[1, np.nan]),
        lambda: column_density_distribution([1, -1], [1, 2], delta_x=1),
        lambda: column_density_distribution([1, 2], [0, 1], delta_x=1),
        lambda: column_density_distribution([1, 2], SimArray([1, 2], "s"), delta_x=1),
    ],
)
def test_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()
