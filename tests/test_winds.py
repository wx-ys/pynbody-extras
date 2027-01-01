"""Directional flow budgets and outflow velocity percentiles."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import UnitsException

from pynbodyext.calculate import CalculatorBase
from pynbodyext.properties import RadialTransport, WindProfile


@pytest.fixture
def gas():
    s = pynbody.new(gas=8)
    s["mass"].units, s["pos"].units, s["vel"].units = "Msol", "kpc", "kpc Gyr^-1"
    s["mass"][:] = [1, 1, 1, 3, 4, 5, 6, 7]
    s["pos"][:] = [[0, 0, 1], [0, 0, -1], [0, 0, 1], [0, 0, -1], [1, 0, 0], [0, 2, 0], [0, 0, 0], [0, 0, 3]]
    s["vel"][:] = [[5, 0, 1], [1, 0, -2], [3, 0, 4], [0, 0, 1], [3, 0, 0], [0, -1, 0], [0, 0, 99], [0, 0, 99]]
    return s


def test_bidirectional_budget_and_distinct_mass_and_flux_weights(gas):
    # Retain the historical interpolation control on distinct velocities.
    calc = WindProfile(
        [0, "2 kpc", 3], percentiles=(0, 50, 100), line_of_sight=(1, 0, 0), percentile_method="interpolated"
    )
    empirical = WindProfile([0, "2 kpc", 3], percentiles=(0, 50, 100))(gas)
    np.testing.assert_allclose(empirical["flux_velocity"].in_units("kpc Gyr^-1")[0, 0], [1, 4, 4])
    result = CalculatorBase.from_key(calc.signature_key)(gas)
    np.testing.assert_allclose(result["outflow_mass_flux"].in_units("Msol Gyr^-1"), [[3.5, 6], [0, 0]])
    np.testing.assert_allclose(result["inflow_mass_flux"].in_units("Msol Gyr^-1"), [[-1.5, 0], [0, -5]])
    np.testing.assert_allclose(result["outflow_momentum_flux"].in_units("Msol kpc Gyr^-2"), [[10.5, 18], [0, 0]])
    np.testing.assert_allclose(result["inflow_momentum_flux"].in_units("Msol kpc Gyr^-2"), [[1.5, 0], [0, 5]])
    expected = RadialTransport([0, 2, 3])(gas)["mass_flux"][:, 0]
    np.testing.assert_allclose(result["mass_flux"].sum(axis=1), expected)
    np.testing.assert_allclose(result["mass_velocity"].in_units("kpc Gyr^-1")[0, 0], [1, 2, 4])
    np.testing.assert_allclose(result["flux_velocity"].in_units("kpc Gyr^-1")[0, 0], [1, 2.5, 4])
    np.testing.assert_allclose(result["mass_los_velocity"].in_units("kpc Gyr^-1")[0, 0], [1, 3, 5])
    assert np.isnan(result["mass_velocity"][1]).all()


def test_speed_cut_rotation_and_explicit_hubble_flow(gas):
    base = WindProfile([0, 2], vmin="2 kpc Gyr^-1")(gas)
    scaled = WindProfile([0, 2], axis=(-1, 0, 0), v200=4, min_v200=0.5)(gas)
    np.testing.assert_allclose(base["outflow_mass_flux"], scaled["outflow_mass_flux"][:, ::-1])
    np.testing.assert_allclose(base["outflow_mass_flux"].in_units("Msol Gyr^-1"), [[3, 6]])
    out = WindProfile([0, 2], hubble_rate="1 Gyr^-1")(gas)
    np.testing.assert_allclose(out["mass_flux"].in_units("Msol Gyr^-1"), [[5, 8]])
    np.testing.assert_array_equal(gas["vz"][:3], [1, -2, 4])


@pytest.mark.parametrize(
    "opts",
    [
        {"axis": (0, 0, 0)},
        {"line_of_sight": (0, 0)},
        {"polar_angle_deg": 90},
        {"vmin": -1},
        {"min_v200": 1},
        {"v200": 0},
        {"percentiles": (120,)},
        {"percentiles": ()},
        {"hubble_rate": np.inf},
    ],
)
def test_invalid_cut_and_geometry(gas, opts):
    with pytest.raises(ValueError):
        WindProfile([0, 1], **opts)(gas)


def test_exact_cone_boundary_and_empty_outflow(gas):
    gas["pos"][0] = [1, 0, 1]
    recipe = WindProfile([0, 2])
    out = recipe(gas[:1])
    assert out["outflow_mass_flux"][0, 0] > 0
    empty = recipe(gas[3:4])
    assert np.isnan(empty["flux_velocity"]).all()
    assert np.all(empty["outflow_mass_flux"] == 0)


def test_units_and_repeated_rows(gas):
    calc = WindProfile(SimArray([0, 2000], "pc"), vmin=1)
    out = calc(gas[[0, 0, 1]])
    np.testing.assert_allclose(out["mass_flux"].in_units("Msol Gyr^-1"), [[2, 0]])
    with pytest.raises(UnitsException):
        WindProfile([0, 1], hubble_rate="2 kpc")(gas)
