"""Hot-gas weighting on physical volumes, apertures and resolved projections."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, InMemoryResultStore
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import GasProjection, ParamSum, SpectroscopicTemperature


@pytest.fixture
def hot():
    sim = pynbody.new(gas=5, star=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "g"
    gas = sim.gas
    gas["pos"][:] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [4, 0, 0]]
    gas["vel"][:] = [[1, 0, -2], [3, 0, 4], [0, 0, 3], [4, 0, 9], [0, 0, 8]]
    gas["mass"][:] = [4, 3, 2, 1, 8]
    gas["rho"] = SimArray([2, 3, 1, 1, 2], "g cm^-3")
    gas["temp"] = SimArray([1, 16, 0.1, 1, 20], "1e7 K")
    gas["ne"] = SimArray([1, 2, 3, 0, 9], "cm^-3")
    gas["nH"] = SimArray([1, 3, 1, 1, 0], "cm^-3")
    gas["band"] = SimArray([3, 1, 0, 2, 1], "erg cm^3 s^-1")
    return sim


def sky():
    return Bin1D("x", edges=[-1, 2, 5]) @ Bin1D("y", edges=[-1, 2])


@pytest.mark.parametrize("size", [16, 17])
@pytest.mark.parametrize("name", ["radial_edges", "temperature_cuts"])
def test_shell_axis_replay_across_inline_limit(hot, name, size):
    if name == "radial_edges":
        axis = SimArray(700.0 * np.arange(size), "pc")
        options = {"radial_edges": axis}
        expected, unit = 0.7 * np.arange(size), "kpc"
        # The selected gas within the first two shells has radii 0 and 1 kpc.
        cells = [(0, 0), (1, 0)]
    else:
        axis = SimArray(np.arange(1.0, size + 1), "1e7 K")
        options = {"radial_edges": [0, 2], "temperature_cuts": axis}
        expected, unit = 1e7 * np.arange(1, size + 1), "K"
        # Both temperatures lie exactly on a cut and belong to the higher phase.
        cells = [(0, 1), (0, 16)]
    calc = SpectroscopicTemperature(min_temperature=1e7, **options)
    key = calc.signature_key
    axis[:] = -1
    restored = CalculatorBase.from_key(key)
    assert restored.signature_key == key == calc.signature_key
    if size == 16:
        assert isinstance(getattr(restored, name), SimArray)
    for recipe in (calc, restored):
        data = recipe(hot.gas)
        np.testing.assert_allclose(data[name].in_units(unit), expected)
        for cell, temperature in zip(cells, (1e7, 16e7), strict=True):
            assert data["count"][cell] == 1
            assert data["spectroscopic_temperature"].in_units("K")[cell] == pytest.approx(temperature)


@pytest.mark.parametrize("size", [32, 33])
def test_float32_shell_membership_is_independent_of_recipe_size(hot, size):
    radial = SimArray(np.arange(size) * 0.001, "Mpc", dtype=np.float32)
    cuts = SimArray(np.arange(1, size + 1) * 0.001, "1e10 K", dtype=np.float32)
    calc = SpectroscopicTemperature(min_temperature=1e7, radial_edges=radial, temperature_cuts=cuts)
    for recipe in (calc, CalculatorBase.from_key(calc.signature_key)):
        data = recipe(hot.gas)
        # The 1 kpc particle and the 1e7 K particle belong on the upper sides.
        np.testing.assert_array_equal(data["count"].sum(axis=1)[:2], [1, 1])
        assert data["count"][0, 1] == 1
        assert data["count"][1, 16] == 1


def test_shell_replay_resolves_calculated_boundaries_with_units(hot):
    hot.gas["width"] = SimArray(np.full(5, 100.0), "pc")
    hot.gas["cut"] = SimArray(np.full(5, 1.0), "1e7 K")
    calc = SpectroscopicTemperature(
        min_temperature=1e7, radial_edges=(0, ParamSum("width"), "2 kpc"), temperature_cuts=[ParamSum("cut")]
    )
    restored = CalculatorBase.from_key(calc.signature_key)
    assert restored.signature_key == calc.signature_key
    data = restored(hot.gas)
    np.testing.assert_allclose(data["radial_edges"].in_units("kpc"), [0, 0.5, 2])
    np.testing.assert_allclose(data["temperature_cuts"].in_units("K"), [5e7])
    np.testing.assert_array_equal(data["count"], [[1, 0], [0, 1]])


def test_two_temperatures_and_empty_weights(hot):
    calc = SpectroscopicTemperature(
        sky(), min_temperature="1e7 K", max_temperature="2e8 K", xray_coefficient_field="band"
    )
    with np.errstate(invalid="raise", divide="raise"):
        result = calc(hot.gas)
    np.testing.assert_array_equal(result["count"], [[2], [1]])
    # Selected particle volumes 2 and 1 cm^3, EM weights 2 and 6, band weights 6 and 6.
    np.testing.assert_allclose(result["mass_weighted_temperature"].in_units("K"), [[52e7 / 7], [1e7]])
    np.testing.assert_allclose(result["emission_measure"], [[8], [0]])
    np.testing.assert_allclose(result["emission_weighted_temperature"], [[12.25e7], [np.nan]])
    np.testing.assert_allclose(result["spectroscopic_temperature"], [[4e7], [np.nan]])
    np.testing.assert_allclose(
        result["spectroscopic_weight"].in_units("cm^-3 keV^-3/4"),
        [[2.5 * (1e7 * units.k.in_units("keV K^-1")) ** (-0.75)], [0]],
    )
    np.testing.assert_allclose(result["xray_temperature"], [[8.5e7], [np.nan]])
    np.testing.assert_allclose(result["xray_luminosity"].in_units("erg s^-1"), [[12], [0]])
    np.testing.assert_allclose(result["velocity"].in_units("km s^-1"), [[1], [np.nan]])
    np.testing.assert_allclose(result["dispersion"], [[3], [np.nan]])
    assert result["velocity_weight"] == "xray_luminosity"


def test_shells_match_pixels_and_stable_velocity_translation(hot):
    sim = hot.gas
    calc = SpectroscopicTemperature(radial_edges=[0, "2 kpc", 4], min_temperature=1e7)
    a = calc(sim)
    np.testing.assert_allclose(a["spectroscopic_temperature"], [[4e7], [np.nan]])
    np.testing.assert_allclose(a["velocity"], [[2.5], [np.nan]])
    np.testing.assert_allclose(a["dispersion"], [[np.sqrt(6.75)], [np.nan]])
    assert a["velocity_weight"] == "emission_measure"
    assert "xray_luminosity" not in a
    sim["vz"][:] += 1e10
    b = calc(sim)
    np.testing.assert_allclose(b["dispersion"], a["dispersion"])
    np.testing.assert_allclose(np.asarray(b["velocity"]) - 1e10, a["velocity"])
    phases = SpectroscopicTemperature(
        radial_edges=[0, 2], min_temperature=1e7, temperature_cuts=["1.6e8 K"], los_axis="x"
    )(sim)
    np.testing.assert_allclose(phases["spectroscopic_temperature"], [[1e7, 16e7]])
    np.testing.assert_allclose(phases["velocity"], [[1, 3]])
    np.testing.assert_allclose(phases["dispersion"], [[0, 0]])


def test_replayed_nondefault_view_and_direct_emissivity_agree_with_projection(hot):
    g = hot.gas
    g["emissivity"] = (g["ne"] * g["nH"] * g["band"]).in_units("W m^-3")
    bins = Bin1D("y", edges=[-2, 2]) @ Bin1D("z", edges=[-2, 2])
    calc = SpectroscopicTemperature(bins, min_temperature="1e6 K", emissivity_field="emissivity")
    calc = calc.filter(FamilyFilter("gas"))
    store = InMemoryResultStore()
    calc.run(hot, store=store)
    restored = CalculatorBase.from_key(calc.signature_key).run(hot, store=store)
    assert restored.from_store
    result = restored.value
    assert result["los_axis"] == "x"
    np.testing.assert_allclose(result["velocity"], [[2]])
    np.testing.assert_allclose(result["dispersion"], [[1]])
    np.testing.assert_allclose(
        result["xray_luminosity"], GasProjection(bins, xray_coefficient_field="band")(g)["xray_luminosity"]
    )


@pytest.mark.parametrize(
    "options",
    [
        {"min_temperature": 0},
        {"min_temperature": np.inf},
        {"max_temperature": 1e6},
        {"emissivity_field": "a", "xray_coefficient_field": "b"},
        {"los_axis": "x"},
        {"radial_edges": [0, 1]},
        {"temperature_cuts": [1e7]},
    ],
)
def test_inconsistent_hot_gas_selection(hot, options):
    with pytest.raises(ValueError):
        SpectroscopicTemperature(sky(), **({"min_temperature": 1e7} | options))(hot.gas)


def test_missing_model_input_has_no_implicit_fallback(hot, monkeypatch):
    calc = SpectroscopicTemperature(sky(), min_temperature=1e7)
    with pytest.raises(ValueError, match="gas"):
        calc(hot)
    del hot.gas["ne"]
    monkeypatch.setattr(hot, "_derive_array", lambda *_: pytest.fail("implicit ionization lookup"))
    with pytest.raises(KeyError):
        calc(hot.gas)
