"""Signed disk transport and normalization by an independent scalar SFR."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, InMemoryResultStore, Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParamSum, RadialTransport
from pynbodyext.properties.flows import MassLoading, PlanarTransport
from pynbodyext.transforms import ShiftVelTo


@pytest.fixture
def wind():
    sim = pynbody.new(gas=7, star=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "kpc Gyr^-1", "Msol"
    g = sim.gas
    g["pos"][:] = [[2, 0, 0], [1, 0, 1], [0, 0, -1], [1, 1, 2], [0, 0, -3], [0, 0, 4], [0, 0, -5]]
    g["vel"][:] = [[0, 0, 99], [4, 0, 3], [0, 0, -2], [0, 0, -5], [0, 0, 1], [0, 0, 8], [0, 0, -7]]
    g["mass"][:] = [99, 2, 3, 4, 6, 7, 8]
    g["Z"] = np.array([0.0, 0.1, 0.2, 0.0, 0.3, 0.5, 0.0])
    g["temp"] = SimArray([2, 1, 2, 1, 2, 1, 2], "10000 K")
    sim.star["sfr"] = SimArray([2.0], "Msol Gyr^-1")
    return sim


def test_lower_and_upper_fluxes_signed_away_from_plane(wind):
    data = PlanarTransport([0, 2, 4], temperature_cuts=["2e4 K"], metal_fraction_field="Z")(wind.gas)
    np.testing.assert_allclose(data["height_edges"].in_units("pc"), [0, 2000, 4000])
    np.testing.assert_allclose(
        data["mass_flux_by_side"].in_units("Msol Gyr^-1"), [[[0, 3], [3, 0]], [[0, -10], [-3, 0]]]
    )
    np.testing.assert_allclose(data["mass_flux"].in_units("Msol Gyr^-1"), [[3, 3], [-10, -3]])
    np.testing.assert_allclose(data["metal_mass_flux"].in_units("Msol Gyr^-1"), [[0.3, 0.6], [0, -0.9]])
    np.testing.assert_allclose(data["kinetic_energy_flux"].in_units("Msol kpc^2 Gyr^-3"), [[37.5, 6], [-125, -1.5]])
    for name in ("mass_flux", "metal_mass_flux", "kinetic_energy_flux"):
        np.testing.assert_allclose(data[name], data[name + "_by_side"].sum(axis=-1))


def test_uniform_vertical_stream_cancels_and_shift_is_reverted(wind):
    gas = wind.gas
    gas["vz"][:] = 2
    gas["mass"][:] = 3
    calc = PlanarTransport(["1 kpc", 2], vmin="2 kpc Gyr^-1")
    np.testing.assert_allclose(calc(gas)["mass_flux_by_side"].in_units("Msol Gyr^-1"), [[[-6, 6]]])
    assert float(calc(gas)["mass_flux"][0, 0]) == 0
    shifted = calc.transform(ShiftVelTo(np.array([0.0, 0.0, 2.0])))
    # The Pipeline owns frame restoration between named sibling measurements.
    pair = Pipeline({"rest": shifted, "stream": calc})(gas)
    assert not np.any(pair["rest"]["mass_flux_by_side"])
    np.testing.assert_allclose(pair["stream"]["mass_flux_by_side"].in_units("Msol Gyr^-1"), [[[-6, 6]]])
    np.testing.assert_array_equal(gas["vz"], 2)


def test_replay_loading_keeps_zero_sfr_and_empty_cells(wind):
    gas = FamilyFilter("gas")
    out = PlanarTransport([1, 2, 4], direction="outflow", metal_fraction_field="Z").filter(gas)
    source = Pipeline({"outflow": out, "sfr": ParamSum("sfr").filter(FamilyFilter("star"))})
    calc = MassLoading(source=source)
    replay = CalculatorBase.from_key(calc.signature_key)
    store = InMemoryResultStore()
    live = calc.run(wind, store=store)
    hit = replay.run(wind, store=store)
    assert hit.from_store and hit.store_ref == live.store_ref
    result = hit.value
    np.testing.assert_allclose(result["mass_loading"], [[6], [0]])
    np.testing.assert_allclose(result["metal_loading"], [[0.9], [0]])
    np.testing.assert_allclose(result["outflow_metallicity"], [[0.15], [np.nan]])
    wind.star["sfr"][:] = 0
    with np.errstate(divide="raise", invalid="raise"):
        zero = calc(wind)
    assert np.isnan(zero["mass_loading"]).all() and np.isnan(zero["metal_loading"]).all()
    np.testing.assert_allclose(zero["mass_flux"].in_units("Msol Gyr^-1"), [[12], [0]])
    assert zero["outflow_metallicity"][0, 0] == pytest.approx(0.15)


def test_repeated_particles_cosmology_and_metal_mass(wind):
    wind.properties.update(a=0.5, h=0.25)
    wind["pos"].units = "kpc a h^-1"
    wind.gas["met"] = SimArray([0, 1, 2, 0, 0, 0, 0], "Msol")
    g = wind.gas[[1, 2, 2, 4]]
    data = PlanarTransport(["2 kpc", "4 kpc"], metal_mass_field="met", direction="outflow")(g)
    np.testing.assert_allclose(data["metal_mass_flux"].in_units("Msol Gyr^-1"), [[5.5]])
    np.testing.assert_allclose(data["mass_flux"].in_units("Msol Gyr^-1"), [[9]])
    with pytest.warns(UserWarning, match="no particles"):
        empty = PlanarTransport([0, 1], direction="inflow")(wind.gas[:0])
    assert not np.any(empty["mass_flux"])


def test_loading_supports_radial_profile_and_checks_direction_and_units(wind):
    gas = FamilyFilter("gas")
    flow = RadialTransport([0, 4], direction="outflow").filter(gas)
    sfr = ParamSum("sfr").filter(FamilyFilter("star"))
    result = MassLoading(source=Pipeline({"outflow": flow, "sfr": sfr}))(wind)
    assert "metal_loading" not in result
    np.testing.assert_allclose(result["mass_loading"], result["mass_flux"].in_units("Msol Gyr^-1") / 2)
    with pytest.raises(ValueError, match="outflow"):
        MassLoading(source=Pipeline({"outflow": PlanarTransport([1, 2]), "sfr": sfr}))(wind)
    with pytest.raises(ValueError, match="sfr"):
        MassLoading(source=Pipeline({"outflow": flow, "sfr": ParamSum("mass")}))(wind)
    wind.star["sfr"][:] = -1
    with pytest.raises(ValueError, match="sfr"):
        MassLoading(source=Pipeline({"outflow": flow, "sfr": sfr}))(wind)


@pytest.mark.parametrize(
    "options",
    [
        {"height_edges": [-1, 1]},
        {"height_edges": [1, 1]},
        {"height_edges": [np.inf]},
        {"direction": "up"},
        {"vmin": -1},
        {"temperature_cuts": [0]},
        {"metal_mass_field": "met", "metal_fraction_field": "Z"},
    ],
)
def test_invalid_options(wind, options):
    with pytest.raises(ValueError):
        PlanarTransport(**({"height_edges": [0, 1]} | options))(wind.gas)
