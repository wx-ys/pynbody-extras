"""Controls on units, masks, recipe identity and geometry in observed maps."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import (
    LensingMap,
    LensingProfile,
    ParticleDeposit,
    XRayBands,
    XRayObservation,
    lensing_map,
    lensing_profile,
    observation_geometry,
    xray_band_table,
    xray_observation,
)

SURFACE = "Msol kpc^-2"


def source():
    sim = pynbody.new(dm=2)
    sim["pos"] = SimArray([[0.5, 0.5, 0], [0.5, 1.5, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 2.0], "Msol")
    cells = Bin1D("x", edges=[0, 1]) @ Bin1D("y", edges=[0, 1, 2])
    return sim, ParticleDeposit(cells, method="ngp")


def lens_input(entry, value):
    if entry == "annuli":
        return lensing_profile([0, 1], [1], value)
    if entry == "image":
        return lensing_map({"density": SimArray([[1.0]], SURFACE)}, value)
    if entry == "annular recipe":
        return LensingProfile(Bin1D("rxy", edges=[0, 1]), value).signature_key
    return LensingMap(value, source=source()[1]).signature_key


@pytest.mark.parametrize("entry", ["annuli", "image", "annular recipe", "map recipe"])
@pytest.mark.parametrize("value", [np.inf, 10.0])
def test_wrapped_temperature_cannot_become_a_lens_or_foreground_recipe(entry, value):
    with pytest.raises((ValueError, units.UnitsException)):
        lens_input(entry, np.ma.array(SimArray(value, "K"), mask=False))


@pytest.mark.parametrize("entry", ["annuli", "image", "annular recipe", "map recipe"])
@pytest.mark.parametrize("value", [np.inf, 10.0])
def test_missing_critical_surface_density_has_no_foreground_alias(entry, value):
    with pytest.raises(ValueError, match="mask"):
        lens_input(entry, np.ma.array(SimArray(value, SURFACE), mask=True))


def test_foreground_units_replay_and_known_zero_convergence():
    sim, deposit = source()
    value = np.ma.array(SimArray(np.inf, "Msol pc^-2"), mask=False)
    for entry in ("annular recipe", "map recipe"):
        assert lens_input(entry, value) == lens_input(entry, np.inf)
    node = LensingMap(value, source=deposit)
    restored = CalculatorBase.from_key(node.signature_key)
    np.testing.assert_array_equal(restored(sim)["kappa"], 0)
    assert restored.sigma_crit == "foreground"


def test_calibrated_infinite_and_finite_surface_densities_use_their_source_epoch():
    sim, _ = source()
    sim.properties["a"] = 0.5
    for scalar, expected in [(np.inf, 0.0), (5.0, 0.1)]:
        critical = SimArray(scalar, "Msol kpc^-2 a^-1")
        critical.sim = sim
        data = lensing_map({"density": SimArray([[1.0]], SURFACE)}, np.ma.array(critical, mask=False))
        assert float(data["kappa"][0, 0]) == pytest.approx(expected)


@pytest.mark.parametrize("hidden", [-1.0, 1.0e20])
@pytest.mark.parametrize("critical", [10.0, np.inf])
def test_missing_surface_density_stays_unknown_even_in_the_foreground(critical, hidden):
    density = np.ma.array(SimArray([[0.0, hidden, 1e-5]], "Msol pc^-2"), mask=[[False, True, False]])
    q = lensing_map({"density": density}, critical)
    np.testing.assert_allclose(q["sigma"], [[0, np.nan, 10]])
    np.testing.assert_allclose(q["kappa"], [[0, np.nan, 10.0 / critical]])
    with pytest.raises(ValueError, match="unit"):
        lensing_map({"density": np.ones((2, 1))}, critical)


@pytest.mark.parametrize("bound", [False, True])
def test_lensing_map_owns_its_geometry_and_recovers_the_original_mass(bound):
    sim, deposit = source()
    plane = deposit(sim)
    if bound:
        node = LensingMap(10, source=deposit)
        lens = CalculatorBase.from_key(node.signature_key).process(plane)
    else:
        lens = lensing_map(plane, 10)
    assert lens["x_edges"] is lens["edges"][0]
    assert lens["y_edges"] is lens["edges"][1]
    for key in ("cell_measure", "x_edges", "y_edges"):
        assert not np.shares_memory(lens[key], plane[key])
    plane["cell_measure"][0, 0] = 11
    plane["x_edges"][0] = -2
    plane["edges"][1][-1] = 5
    plane["density"][:] = 0
    codec = ValueCodec(portable_only=True)
    for measured in (lens, codec.decode(codec.encode(lens))):
        mass = measured["kappa"] * measured["cell_measure"] * measured["sigma_crit"]
        assert float(mass.in_units("Msol").sum()) == pytest.approx(3)
        np.testing.assert_allclose(measured["edges"][0], [0, 1])
        np.testing.assert_allclose(measured["y_edges"], [0, 1, 2])


def table(z):
    model = xray_band_table([1e6, 1e8], [0.5, 1, 2], [[1.0, 10.0]] * 2, bands={"soft": (0.5, 1)}, redshift=0.1)
    return {**model, "redshift": z}


def sky(z):
    return {
        "redshift": z,
        "x_axis": "x",
        "y_axis": "y",
        "los_axis": "z",
        "x_edges": SimArray([1.0, 3.0], "kpc"),
        "y_edges": SimArray([-1.0, 1.0], "kpc"),
        "pixel_area": SimArray([[4.0]], "kpc^2"),
        "bands": {
            "soft": {
                "limits_keV": [0.5, 1.0],
                "luminosity": SimArray([[10.0]], "erg s^-1"),
                "photon_luminosity": SimArray([[2.0]], "s^-1"),
            }
        },
    }


@pytest.mark.parametrize("entry", ["recipe", "observation"])
@pytest.mark.parametrize("z", [SimArray(0.1, "kpc"), np.ma.array(0.1, mask=True), np.nan, np.inf, -1e-14])
def test_invalid_redshift_cannot_enter_a_table_recipe_or_flux_measurement(entry, z):
    with pytest.raises((ValueError, units.UnitsException)):
        if entry == "recipe":
            XRayBands(table(z), hardness=None)
        else:
            geometry = observation_geometry(0.0 if float(np.asarray(z)) < 0 else 0.1, luminosity_distance=10)
            xray_observation(sky(z), geometry)


@pytest.mark.parametrize("wrapped", [False, True])
def test_xray_redshift_scale_is_canonical_through_recipe_and_photon_conversion(wrapped):
    z = SimArray(1.0, "0.1")
    if wrapped:
        z = np.ma.array(z, mask=False)
    source = XRayBands(table(z), hardness=None)
    assert source.signature_key == XRayBands(table(0.1), hardness=None).signature_key
    geometry = observation_geometry(0.1, luminosity_distance=10)
    node = XRayObservation(geometry, source=source, effective_area={"soft": 3}, exposure=4)
    for out in (node.process(sky(z)), CalculatorBase.from_key(node.signature_key).process(sky(z))):
        band = out["bands"]["soft"]
        expected = 2 * 1.1 / (4 * np.pi * units.Unit("10 Mpc").ratio("cm") ** 2)
        np.testing.assert_allclose(band["photon_flux"], expected, rtol=1e-14, atol=0)
        np.testing.assert_allclose(band["expected_counts"], expected * 12, rtol=1e-14, atol=0)


def test_observation_edges_and_band_limits_survive_upstream_edits():
    data = sky(0.1)
    out = xray_observation(data, observation_geometry(0.1, luminosity_distance=10), aperture=2)
    data["x_edges"][0] = 20
    data["y_edges"][-1] = 3
    data["bands"]["soft"]["limits_keV"][0] = 4
    np.testing.assert_array_equal(out["x_edges"], [1, 3])
    np.testing.assert_array_equal(out["y_edges"], [-1, 1])
    np.testing.assert_array_equal(out["bands"]["soft"]["limits_keV"], [0.5, 1])
    assert out["aperture_mask"][0, 0]


@pytest.mark.parametrize("kind", ["radial", "map"])
def test_new_lens_recipes_skip_old_cache_entries_but_preserve_pinned_values(kind, monkeypatch):
    from pynbodyext.calculate import InMemoryResultStore

    sim, projection = source()
    store = InMemoryResultStore()
    model = LensingMap if kind == "map" else LensingProfile

    def make():
        if kind == "map":
            return LensingMap(10.0, source=projection)
        return LensingProfile(Bin1D("rxy", edges=[0, 1, 2]), 10.0)

    with monkeypatch.context() as legacy:
        legacy.setattr(model, "signature_version", 0)
        old = make().run(sim, store=store)
    fresh = make().run(sim, store=store)
    assert not fresh.from_store and fresh.store_ref != old.store_ref
    assert CalculatorBase.from_key(make().signature_key).run(sim, store=store).from_store
    with pytest.warns(UserWarning, match="signature_version 0"):
        pinned = store.fetch(old.store_ref)
    np.testing.assert_array_equal(pinned.value["kappa"], fresh.value["kappa"])


def test_calibration_changes_remain_distinct_after_redshift_normalization():
    model = XRayBands(table(0.1), hardness=None)
    shifted = xray_band_table([1e6, 1e8], [0.5, 1, 2], [[1.0, 10.0]] * 2, bands={"soft": (0.5, 1)}, redshift=0)
    assert model.signature_key != XRayBands(shifted, hardness=None).signature_key
    assert model.signature_version == 2 and XRayObservation.signature_version == 1
    with pytest.raises(ValueError, match="redshift"):
        xray_observation(sky(0.1), observation_geometry(0.2, luminosity_distance=10))
