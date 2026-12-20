"""Gas composition, signed source terms and integration with existing gas measurements."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import (
    CGMProfile,
    ColumnDensity,
    FreeFallProfile,
    GasProjection,
    HaloEquilibrium,
    Sightline,
    SpectroscopicTemperature,
    XRayBands,
    xray_band_table,
)
from pynbodyext.properties.species import GasSpecies

MP = units.m_p.in_units("g")
ME = units.m_e.in_units("g")


@pytest.fixture
def galaxy():
    sim = pynbody.new(gas=3, dm=1)
    sim["mass"].units, sim["pos"].units, sim["vel"].units = "Msol", "kpc", "km s^-1"
    sim["x"][:] = [0.25, 0.5, 0.75, 0]
    sim["mass"][:] = [1, 2, 3, 10]
    gas = sim.gas
    gas["rho"] = SimArray(MP * np.array([2.0, 4.0, 8.0]), "g cm^-3")
    gas["abundance"] = SimArray(np.tile([0.5, 0.3, 0.2, 0.0], (3, 1)), "1")
    gas["H"] = SimArray(np.full(3, 0.5), "1")
    gas["HI"] = SimArray([1.0, 0.5, 0.0], "1")
    gas["HII"] = SimArray([0.0, 0.25, 0.5], "1")
    gas["H2"] = SimArray([0.0, 0.25, 0.5], "1")
    gas["xe"] = SimArray([0.0, 0.25, 1.25], "1")
    gas["net"] = SimArray(MP * np.array([-2.0, 2.0, 0.0]), "erg cm^3 s^-1")
    gas["u"] = SimArray([4.0, 6.0, 8.0], "erg g^-1")
    gas["temp"] = SimArray([1e6, 2e6, 4e6], "K")
    gas["smooth"] = SimArray([0.2, 0.2, 0.2], "kpc")
    return sim


def species():
    return GasSpecies(
        hydrogen_fraction=("abundance", 0),
        electron_abundance="xe",
        hi_fraction="HI",
        hii_fraction="HII",
        h2_fraction="H2",
        cooling_field="net",
        cooling_basis="nH_squared",
        positive="heating",
        thermal_field="u",
    )


def test_hydrogen_nuclei_electrons_and_cooling_signs(galaxy):
    keys = set(galaxy.gas.keys())
    data = CalculatorBase.from_key(species().signature_key)(galaxy)
    assert set(galaxy.gas.keys()) == keys
    for key, expected in {
        "nH": [1, 2, 4],
        "nHI": [1, 1, 0],
        "nHII": [0, 0.5, 2],
        "nH2": [0, 0.25, 1],
        "ne": [0, 0.5, 5],
    }.items():
        np.testing.assert_allclose(data[key].in_units("cm^-3"), expected)
    np.testing.assert_allclose(data["nHI"] + data["nHII"] + 2 * data["nH2"], data["nH"])
    np.testing.assert_allclose(data["cooling_rate"].in_units("erg g^-1 s^-1"), [1, -2, 0])
    np.testing.assert_allclose(data["heating_rate"].in_units("erg g^-1 s^-1"), [0, 2, 0])
    np.testing.assert_allclose(data["cooling_time"].in_units("s"), [4, np.nan, np.nan])


def test_mass_fraction_basis_and_electron_rest_mass(galaxy):
    gas = galaxy.gas
    gas["molecular"] = gas["H2"] * 0.5
    gas["electrons"] = gas["xe"] * (0.5 * ME / MP)
    calc = GasSpecies("H", electron_mass_fraction="electrons", h2_fraction="molecular", fraction_basis="gas")
    data = calc(gas[[2, 0, 2]])
    np.testing.assert_allclose(data["nH2"], [1, 0, 1])
    np.testing.assert_allclose(data["ne"], [5, 0, 5])
    assert set(data) == {"nH", "nH2", "ne"}


def test_detached_fields_apply_active_cosmological_context(galaxy):
    galaxy.properties.update(a=0.5, h=0.5)
    galaxy.gas["rho"].units = "g cm^-3 h^2 a^-3"
    data = GasSpecies(0.5)(galaxy.gas)
    np.testing.assert_allclose(data["nH"].in_units("m^-3"), [2e6, 4e6, 8e6])
    assert data["nH"].sim is None


def test_raw_density_context_and_singleton_selection(galaxy):
    galaxy.properties.update(a=0.5, h=0.5)
    gas = galaxy.gas
    gas["raw_rho"] = np.asarray(gas["rho"]) / 2
    with pytest.raises(ValueError, match="units"):
        GasSpecies("H", density_field="raw_rho")(galaxy)
    model = GasSpecies("H", density_field="raw_rho", density_units="g cm^-3 h^2 a^-3")
    np.testing.assert_allclose(model(galaxy)["nH"], [1, 2, 4])
    assert not units.has_unit(gas["raw_rho"])
    with pytest.raises(ValueError, match="units"):
        GasSpecies("H", density_units="g cm^-3")(galaxy)
    calc = CGMProfile([0, 1], hydrogen_field=model.field("nH"), electron_field=species().field("ne"))
    np.testing.assert_allclose(calc(gas[[1]])["mass"], [[2]])


def test_no_gas_and_empty_source_schema(galaxy):
    dry = pynbody.new(dm=2)
    dry["pos"].units, dry["mass"].units = "kpc", "Msol"
    model = species()
    empty = model(dry)
    for key, array in model(galaxy).items():
        assert empty[key].units == array.units
        assert empty[key].shape == (0,)
    rate = model.field("cooling_rate")
    calc = FreeFallProfile([0, 1], cooling_rate_field=rate)
    result = CalculatorBase.from_key(calc.signature_key)(dry)
    assert result["profile_definition"]["cooling_rate"] == rate.signature_key


def test_indexed_real_hydrogen_mass_recovery(subfind):
    gas = subfind.gas[np.arange(0, 1024, 2)]
    density = GasSpecies("H").field("nH")(gas)
    volume = (gas["mass"] / gas["rho"]).in_units("cm^3", **gas.conversion_context())
    hydrogen_mass = (gas["mass"] * gas["H"]).in_units("g", **gas.conversion_context())
    np.testing.assert_allclose(np.asarray(density * volume) * MP, hydrogen_mass, rtol=5e-7)


def test_derived_cooling_times_keep_only_positive_losses(galaxy):
    gas = galaxy.gas
    gas["raw_u"] = np.asarray(gas["u"]) / 2
    model = GasSpecies(
        "H",
        electron_abundance="xe",
        cooling_field="net",
        cooling_basis="nH_squared",
        positive="heating",
        thermal_field="raw_u",
        thermal_units="4 erg g^-1",
    )
    times = model.field("cooling_time")
    cgm = CGMProfile(
        [0, 1], electron_field=model.field("ne"), hydrogen_field=model.field("nH"), cooling_time_field=times
    )
    np.testing.assert_allclose(cgm(gas)["cooling_mass_fraction"], [[1 / 6]])
    np.testing.assert_allclose(cgm(gas)["cooling_time"].in_units("s"), [[8]])
    for calc in (
        FreeFallProfile([0, 1], cooling_time_field=times),
        HaloEquilibrium([0, 1], cosmic_baryon_fraction=0.16, cooling_time_field=times),
    ):
        result = CalculatorBase.from_key(calc.signature_key)(galaxy)
        np.testing.assert_allclose(result["cooling_time"].in_units("s"), [8])
    gas["times"] = model(gas)["cooling_time"]
    with pytest.raises(ValueError, match="finite"):
        FreeFallProfile(cooling_time_field="times")(galaxy)


@pytest.mark.parametrize(
    ("basis", "unit", "expected"),
    [
        ("specific", "erg g^-1 s^-1", [1, 2, 3]),
        ("volume", "erg cm^-3 s^-1", [1 / (2 * MP), 2 / (4 * MP), 3 / (8 * MP)]),
        ("ne_nH", "erg cm^3 s^-1", [0, 2 / (4 * MP), 60 / (8 * MP)]),
    ],
)
def test_explicit_rate_conventions_with_unlabelled_data(galaxy, basis, unit, expected):
    gas = galaxy.gas
    gas["raw"] = np.array([1.0, 2.0, 3.0])
    opts = {"electron_abundance": "xe", "cooling_field": "raw", "cooling_basis": basis, "positive": "cooling"}
    with pytest.raises(ValueError, match="units"):
        GasSpecies("H", **opts)(gas)
    calc = GasSpecies("H", cooling_units=unit, **opts)
    np.testing.assert_allclose(calc(gas)["cooling_rate"].in_units("erg g^-1 s^-1"), expected)
    assert not units.has_unit(gas["raw"])


def test_derived_inputs_match_explicit_fields_across_pipeline(galaxy):
    gas = galaxy.gas
    bins = Bin1D("x", edges=[0, 0.5, 1]) @ Bin1D("y", edges=[-1, 1])
    table = xray_band_table([1e5, 1e7], [0.5, 1, 2], np.ones((2, 2)), bands={"soft": (0.5, 1), "hard": (1, 2)})

    def measurements(ne, nh, nhi, rate):
        fields = {"electron_field": ne, "hydrogen_field": nh}
        gas_only = Pipeline(
            {
                "cgm": CGMProfile([0, 1], cooling_rate_field=rate, **fields),
                "image": GasProjection(bins, **fields),
                "temp": SpectroscopicTemperature(min_temperature=1e5, radial_edges=[0, 1], **fields),
                "bands": XRayBands(table, **fields),
                "column": ColumnDensity(bins, nhi),
                "ray": Sightline([0, 0, 0], [1, 0, 0], nhi, electron_field=ne),
            }
        ).filter(FamilyFilter("gas"))
        return Pipeline(
            {
                "gas": gas_only,
                "fall": FreeFallProfile(cooling_rate_field=rate),
                "halo": HaloEquilibrium([0, 1], cosmic_baryon_fraction=0.16, cooling_rate_field=rate),
            }
        )

    converted = measurements(*(species().field(k) for k in ("ne", "nH", "nHI", "cooling_rate")))
    stored = measurements("ne", "nH", "nHI", "loss")
    assert converted.signature_key != stored.signature_key
    replay = CalculatorBase.from_key(converted.signature_key)
    assert replay.signature_key == converted.signature_key
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(replay(galaxy)))

    def compare(expected, actual):
        if isinstance(expected, dict):
            assert expected.keys() == actual.keys()
            for k in expected:
                compare(expected[k], actual[k])
        elif isinstance(expected, np.ndarray):
            np.testing.assert_allclose(actual, expected, rtol=1.0e-10, equal_nan=True)

    gas["ne"] = SimArray([0.0, 0.5, 5], "cm^-3")
    gas["nH"] = SimArray([1.0, 2.0, 4.0], "cm^-3")
    gas["nHI"] = SimArray([1.0, 1.0, 0.0], "cm^-3")
    gas["loss"] = SimArray([1.0, -2.0, 0.0], "erg g^-1 s^-1")
    compare(stored(galaxy), data)
    np.testing.assert_allclose(data["gas"]["cgm"]["cooling_mass_fraction"], [[1 / 6]])
    np.testing.assert_allclose(data["fall"]["cooling_time"].in_units("s"), [4, np.nan, np.nan, np.nan])


@pytest.mark.parametrize(
    "options",
    [
        {"hydrogen_fraction": -0.1},
        {"hydrogen_fraction": " "},
        {"hydrogen_fraction": ("abundance", -1)},
        {"hydrogen_fraction": "H", "electron_mass_fraction": "xe", "electron_abundance": "xe"},
        {"hydrogen_fraction": "H", "cooling_field": "net"},
        {"hydrogen_fraction": "H", "cooling_basis": "specific"},
        {"hydrogen_fraction": "H", "cooling_field": "net", "positive": "heating", "cooling_basis": "ne_nH"},
        {"hydrogen_fraction": "H", "fraction_basis": "number"},
    ],
)
def test_invalid_mixtures(options):
    with pytest.raises(ValueError):
        GasSpecies(**options)


def test_no_invented_or_misaligned_sources(galaxy):
    with pytest.raises(KeyError):
        GasSpecies("H", electron_abundance="missing")(galaxy)
    with pytest.raises(ValueError):
        CGMProfile([0, 1], electron_field=species().field("ne").filter(FamilyFilter("gas")))
    with pytest.raises(ValueError):
        CGMProfile([0, 1], electron_field=species().field("nHI"))
    with pytest.raises(ValueError):
        species().field("nSi")
    with pytest.raises(ValueError):
        GasSpecies("H").field("nHII")
    galaxy.gas["HI"][0] = 1.1
    with pytest.raises(ValueError):
        species()(galaxy)
    galaxy.gas["HI"][0] = 1
    galaxy.gas["H2"][0] = 0.5
    with pytest.raises(ValueError):
        species()(galaxy)
