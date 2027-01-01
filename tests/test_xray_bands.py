"""Finite energy channels and photon counts in optically thin gas."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import GasProjection, XRayBands, xray_band_table, xray_emissivity

KEV = units.Unit("keV").ratio("erg")


@pytest.fixture
def gas():
    sim = pynbody.new(gas=2)
    sim["pos"].units = "cm"
    sim["x"][:] = [0.5, 2]
    sim["mass"] = SimArray([2, 4], "g")
    sim["rho"] = SimArray([2, 2], "g cm^-3")
    sim["temp"] = SimArray([1e6, 1e7], "K")
    sim["ne"] = SimArray([1, 2], "cm^-3")
    sim["nH"] = SimArray([1.0, 1.0], "cm^-3")
    return sim


def table(**kwargs):
    return xray_band_table(
        SimArray([1, 100], "1e6 K"),
        SimArray([500, 1500, 4000], "eV"),
        SimArray([[1, 2], [3, 4]], "erg cm^3 s^-1 keV^-1"),
        bands={"soft": (0.5, 1), "hard": (1, 2)},
        **kwargs,
    )


def test_live_hydrogen_endpoint_matches_physical_table_after_replay(gas):
    model = xray_band_table([1e6, 1e8], [0.5, 2, 8], np.ones((2, 2, 2)), hydrogen_density=[1e-4, 0.1])
    gas["nH_test"] = SimArray([1e5, 1e5], "m^-3")
    calc = XRayBands(model, hydrogen_field="nH_test")
    for recipe in (calc, CalculatorBase.from_key(calc.signature_key)):
        assert recipe(gas)["bands"]["soft"]["luminosity"] == pytest.approx(0.75)
    gas["nH_test"][0] = np.nextafter(1e5, np.inf)
    with pytest.raises(ValueError, match="hydrogen density"):
        calc(gas)


def test_xray_uses_field_epoch_for_values_and_table_support(gas):
    source = pynbody.new(gas=2)
    source.properties["a"], gas.properties["a"] = 0.5, 1.0
    model = xray_band_table([1e6, 1e8], [0.5, 2, 8], np.ones((2, 2, 2)), hydrogen_density=[0.25, 1])
    for field, values, unit in (
        ("nH", [0.5, 2], "cm^-3 a"),
        ("ne", [2, 4], "cm^-3 a"),
        ("temp", [2e6, 2e8], "K a"),
    ):
        gas[field].units = unit
        gas[field][:] = values
        gas[field].sim = source
    # Physical emission measures are 0.25 and 4, with a 1.5 keV band.
    calc = XRayBands(model)
    for recipe in (calc, CalculatorBase.from_key(calc.signature_key)):
        assert recipe(gas)["bands"]["soft"]["luminosity"] == pytest.approx(4.25 * 1.5)
    out = xray_emissivity(model, gas["temp"], gas["ne"], gas["nH"])
    np.testing.assert_allclose(out["energy"], [0.375, 3])
    gas["nH"][1] = np.nextafter(2.0, np.inf)
    with pytest.raises(ValueError, match="hydrogen density"):
        calc(gas)
    out = xray_emissivity(model, gas["temp"], gas["ne"], gas["nH"], bounds="zero")
    np.testing.assert_allclose(out["energy"], [0.375, 0])


def test_redshift_clips_partial_bins_and_integrates_photons(gas):
    data = XRayBands(table(redshift=1))(gas)
    soft, hard = data["bands"]["soft"], data["bands"]["hard"]
    # Rest intervals [1,2] and [2,4]. EM = 1,4. Second particle midway in log T.
    np.testing.assert_allclose(soft["luminosity"].in_units("erg s^-1"), 1.5 + 4 * 2.5)
    np.testing.assert_allclose(hard["luminosity"], 4 + 4 * 6)
    sp = 9 * np.log(1.5) + 14 * np.log(2 / 1.5)
    hp = 14 * np.log(2)
    np.testing.assert_allclose(soft["photon_luminosity"].in_units("s^-1"), sp / KEV)
    np.testing.assert_allclose(hard["photon_luminosity"], hp / KEV)
    np.testing.assert_allclose(data["hardness_ratio"], (28 - 11.5) / (28 + 11.5))
    np.testing.assert_allclose(data["photon_hardness_ratio"], (hp - sp) / (hp + sp))


def test_density_temperature_and_metal_interpolation(gas):
    # T, nH and energy. Evaluate halfway along log nH.
    values = np.array([[[1, 1], [3, 3]], [[3, 3], [5, 5]]])
    model = xray_band_table([1e6, 1e8], [0.5, 2, 8], values, hydrogen_density=[0.1, 10], metal_emissivity=values * 2)
    gas["solar"] = SimArray([0, 0.5], "1")
    result = XRayBands(model, metallicity_field="solar")(gas)
    np.testing.assert_allclose(result["bands"]["soft"]["luminosity"], 1.5 * (2 + 4 * 3 * 2))
    with pytest.raises(ValueError, match="metal"):
        XRayBands(model)(gas)


def test_spectral_grid_replay_and_existing_band_projection_agree(gas):
    bins = Bin1D("x", edges=[0, 1, 2, 3]) @ Bin1D("y", edges=[-1, 1])
    calc = XRayBands(table(), bins=bins)
    codec = ValueCodec(portable_only=True)
    result = codec.decode(codec.encode(CalculatorBase.from_key(calc.signature_key)(gas)))
    gas["band"] = SimArray([0.5, 1], "erg cm^3 s^-1")
    expected = GasProjection(bins, sz=False, xray_coefficient_field="band")(gas)
    soft = result["bands"]["soft"]
    np.testing.assert_allclose(soft["luminosity"], expected["xray_luminosity"])
    np.testing.assert_allclose(soft["surface_brightness"], expected["xray_surface_brightness"])
    np.testing.assert_allclose(
        soft["photon_surface_brightness"].in_units("s^-1 cm^-2 sr^-1"),
        soft["photon_luminosity"].view(np.ndarray) / (4 * np.pi * 2),
    )
    assert np.isnan(result["hardness_ratio"][1, 0])
    assert calc.signature_key != XRayBands(table(redshift=1), bins=bins).signature_key


def test_large_table_survives_recipe_round_trip_and_zero_emission(gas):
    model = xray_band_table(np.geomspace(1e5, 1e8, 200), np.geomspace(0.1, 10, 120), np.zeros((200, 119)))
    data = CalculatorBase.from_key(XRayBands(model).signature_key)(gas)
    assert data["bands"]["soft"]["luminosity"] == 0
    assert np.isnan(data["photon_hardness_ratio"])


@pytest.mark.parametrize(
    "temps,energy,values",
    [
        ([1, 2], [1, 2, 8], [[1, 1], [1, 1]]),
        ([2, 1], [0.5, 2, 8], [[1, 1], [1, 1]]),
        ([1, 2], [0.5, 2, 8], [[1], [1]]),
        ([1, 2], [0.5, 2, 8], [[1, -1], [1, 1]]),
        ([1, 2], [0.5, 2, 8], [[1, 1], [np.nan, 1]]),
        ([1, 2], [0, 2, 8], [[1, 1], [1, 1]]),
    ],
)
def test_invalid_spectral_inputs(temps, energy, values):
    with pytest.raises(ValueError):
        xray_band_table(temps, energy, values)


def test_unknown_model_temperature_and_wrong_field_dimensions(gas):
    gas["temp"][0] = 1e4
    with pytest.raises(ValueError, match="temperature"):
        XRayBands(table())(gas)
    gas["temp"][0] = 1e6
    gas["ne"].units = "1"
    with pytest.raises(units.UnitsException):
        XRayBands(table())(gas)
