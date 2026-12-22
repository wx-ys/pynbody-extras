"""Independent analytical checks for local APEC v3 tables and cell emissivities."""

import h5py
import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.properties import XRayBands, apec_band_table, xray_band_table, xray_emissivity

KEV_ERG = units.Unit("keV").ratio("erg")


@pytest.fixture
def spectrum(tmp_path):
    path = tmp_path / "apec_emissivity_v3.h5"
    with h5py.File(path, "w") as f:
        f.attrs["version"] = 3
        f["log_T"] = [6.0, 8.0]
        f["E"] = [0.5, 1.5, 4.0, 8.0]
        f["emissivity_primordial"] = [[1.0, 3.0, 0.0], [9.0, 27.0, 0.0]]
        f["emissivity_metals"] = [[2.0, 2.0, 0.0], [8.0, 8.0, 0.0]]
    return path


def shifted(path):
    return apec_band_table(path, bands={"soft": SimArray([500.0, 1000.0], "eV")}, redshift=1.0)


def test_nested_units_rejected_before_xray_conversion(spectrum):
    with pytest.raises(ValueError, match="unit"):
        apec_band_table(spectrum, bands={"soft": (SimArray(0.5, "keV"), SimArray(1.0, "keV"))})
    with pytest.raises(ValueError, match="unit"):
        xray_emissivity(shifted(spectrum), 1e6, [SimArray(1e6, "m^-3")], 1.0, metallicity=0.0)


def test_masked_xray_gas_preserves_underlying_units(spectrum):
    ne = np.ma.array(SimArray([1e6, 1e6], "m^-3"), mask=[False, True])
    result = xray_emissivity(shifted(spectrum), 1e6, ne, 1.0, metallicity=0.0, bounds="nan")
    np.testing.assert_allclose(result["energy"], [2.0, np.nan])
    np.testing.assert_array_equal(result["valid"], [True, False])


def test_masked_xray_band_limits_rejected(spectrum):
    with pytest.raises(ValueError, match="mask"):
        apec_band_table(spectrum, bands={"soft": np.ma.array([0.5, 1.0], mask=[False, True])})


def test_partial_channels_redshift_photon_midpoints_and_log_temperature(spectrum):
    table = shifted(spectrum)
    # Rest [1, 2] overlaps half a keV in each channel. Midpoint energies are 1 and 2.75 keV.
    # The two integrated primordial spectra have ratio 9 and the metals have ratio 4.
    out = xray_emissivity(
        table,
        SimArray([1.0, 10.0, 100.0], "1e6 K"),
        SimArray(2e6, "m^-3"),
        3.0,
        metallicity=[0.0, 0.5, 1.0],
        batch_size=1,
    )
    primordial = np.array([1.0, 3.0, 9.0])
    metal = np.array([0.0, 1.0, 4.0])
    energy = 6 * (2 * primordial + 2 * metal)
    photons = 6 * (0.5 * (1 + 3 / 2.75) * primordial + (1 + 1 / 2.75) * metal) / KEV_ERG
    np.testing.assert_allclose(out["energy"].in_units("erg cm^-3 s^-1"), energy, rtol=1e-13)
    np.testing.assert_allclose(out["photon"].in_units("cm^-3 s^-1"), photons, rtol=1e-13)
    assert out["valid"].dtype == bool and out["valid"].all()
    np.testing.assert_allclose(table["bands"]["soft"]["limits_keV"], [0.5, 1.0])
    assert table["redshift"] == 1.0


def test_zero_coefficients_and_legacy_linear_convention(spectrum):
    with h5py.File(spectrum, "r+") as f:
        f["emissivity_primordial"][0, 0] = 0.0
        del f["emissivity_metals"]
    with pytest.raises(ValueError, match="metals"):
        apec_band_table(spectrum)
    apec = apec_band_table(spectrum, bands={"soft": (0.5, 1.5), "empty": (4.0, 8.0)}, use_metals=False)
    result = xray_emissivity(apec, [1e6, 1e7, 1e8], 1.0, 1.0)
    np.testing.assert_allclose(result["energy"], [0.0, 4.5, 9.0])
    zeros = xray_emissivity(apec, 1e7, 1.0, 1.0, band="empty")
    assert zeros["energy"].shape == () and zeros["energy"] == 0 and zeros["photon"] == 0
    # The generic recipe retains linear coefficients and exact per-channel photon integration.
    generic = xray_band_table([1e6, 1e8], [0.5, 1.5], [[1.0], [9.0]], bands={"soft": (0.5, 1.5)})
    old = xray_emissivity(generic, 1e7, 1.0, 1.0)
    np.testing.assert_allclose(old["energy"], 5.0)
    np.testing.assert_allclose(old["photon"], 5.0 * np.log(3.0) / KEV_ERG)


def test_recipe_replay_is_independent_of_file_and_matches_volume_sum(spectrum):
    model = shifted(spectrum)
    job = XRayBands(model, metallicity_field="solar", hardness=None)
    with h5py.File(spectrum, "r+") as f:
        f["emissivity_primordial"][:] = 0.0
    assert job.signature_key != XRayBands(shifted(spectrum), metallicity_field="solar", hardness=None).signature_key
    gas = pynbody.new(gas=2)
    gas["temp"] = SimArray([1e7, 1e8], "K")
    gas["ne"] = SimArray([2.0, 3.0], "cm^-3")
    gas["nH"] = SimArray([3.0, 4.0], "cm^-3")
    gas["solar"] = SimArray([0.5, 0.1], "1")
    gas["mass"] = SimArray([2.0, 6.0], "g")
    gas["rho"] = SimArray([2.0, 2.0], "g cm^-3")
    result = CalculatorBase.from_key(job.signature_key)(gas)["bands"]["soft"]
    rates = xray_emissivity(model, gas["temp"], gas["ne"], gas["nH"], metallicity=gas["solar"])
    for key, name in (("energy", "luminosity"), ("photon", "photon_luminosity")):
        np.testing.assert_allclose(np.asarray(rates[key]) @ [1.0, 3.0], result[name])


def test_bounds_missing_values_batch_shapes_and_invalid_inputs(spectrum):
    model = shifted(spectrum)
    temp = np.array([[1e4, 1e6, 1e8], [1e9, np.nan, -1.0]]).T
    out = xray_emissivity(model, temp, 0.0, 1.0, metallicity=0.3, bounds="nan", batch_size=2)
    valid = np.array([[False, True, True], [False, False, False]]).T
    np.testing.assert_array_equal(out["valid"], valid)
    for key in ("energy", "photon"):
        np.testing.assert_array_equal(np.isnan(out[key]), ~valid)
        np.testing.assert_array_equal(out[key][valid], 0.0)
    with pytest.raises(ValueError):
        xray_emissivity(model, 1e5, 1.0, 1.0, metallicity=0.3)
    cut = xray_emissivity(model, [1e5, 1e6], 1.0, 1.0, metallicity=0.3, bounds="zero")
    assert not cut["valid"][0] and cut["energy"][0] == 0.0
    assert xray_emissivity(model, [], 1.0, 1.0, metallicity=0.1)["energy"].shape == (0,)
    for args in ((-1.0, 1.0, 1.0, 0.1), (1e6, -1.0, 1.0, 0.1), (1e6, 1.0, np.inf, 0.1), (1e6, 1.0, 1.0, -0.3)):
        with pytest.raises(ValueError):
            xray_emissivity(model, *args[:3], metallicity=args[3], bounds="zero")
    with pytest.raises(ValueError, match="metal"):
        xray_emissivity(model, 1e6, 1.0, 1.0)
    with pytest.raises(ValueError, match="shape"):
        xray_emissivity(model, np.ones((2, 1)) * 1e6, [1.0, 2.0], 1.0, metallicity=1.0)
    with pytest.raises(units.UnitsException):
        xray_emissivity(model, SimArray([1e6], "s"), 1.0, 1.0, metallicity=0.3)
    for bad in ({"bounds": "clip"}, {"batch_size": True}, {"batch_size": 0}, {"band": "absent"}):
        with pytest.raises(ValueError):
            xray_emissivity(model, 1e6, 1.0, 1.0, metallicity=1.0, **bad)


@pytest.mark.parametrize("bad", ["version", "log_T", "E", "shape", "negative", "NaN", "log_nH", "external"])
def test_bad_tables_rejected(spectrum, bad):
    with h5py.File(spectrum, "r+") as f:
        if bad == "version":
            f.attrs["version"] = 2
        elif bad in ("log_T", "E"):
            f[bad][0] = f[bad][1]
        elif bad == "shape":
            del f["emissivity_metals"]
            f["emissivity_metals"] = [[1.0, 2.0, 3.0]]
        elif bad == "log_nH":
            f["log_nH"] = [-6.0, -5.0]
        elif bad == "external":
            del f["E"]
            f["E"] = h5py.ExternalLink("missing.h5", "edges")
        else:
            f["emissivity_primordial"][0, 0] = -1.0 if bad == "negative" else np.nan
    with pytest.raises(ValueError):
        shifted(spectrum)


def test_observer_limits_must_fit_in_source_grid(spectrum):
    with pytest.raises(ValueError, match="outside"):
        apec_band_table(spectrum, bands={"hard": (2.0, 8.0)}, redshift=0.1)
    with pytest.raises(ValueError, match="redshift"):
        apec_band_table(spectrum, redshift=-0.4)


def test_density_axis_masked_temperatures_and_noncontiguous_inputs():
    grid = np.array([[[1.0], [3.0]], [[3.0], [5.0]]])
    table = xray_band_table(
        [1e6, 1e8],
        [0.5, 1.5],
        grid,
        bands={"soft": (0.5, 1.5)},
        hydrogen_density=[0.1, 10.0],
        metal_emissivity=2.0 * grid,
    )
    t = np.ma.array([[1e6, 1e7, 1e8], [1e7, 1e8, 1e6]], mask=[[0, 0, 1], [1, 0, 0]]).T
    dens = np.array([[1.0, 1.0, 1.0], [1.0, 10.0, 0.01]]).T
    r = xray_emissivity(table, t, 1.0, dens, metallicity=0.5, bounds="nan", batch_size=2)
    np.testing.assert_allclose(r["energy"], [[4.0, np.nan], [6.0, 100.0], [np.nan, np.nan]])
    np.testing.assert_array_equal(r["valid"], np.isfinite(r["energy"]))
    with pytest.raises(ValueError):
        xray_emissivity(table, t, 1.0, dens, metallicity=0.5, bounds="zero")


def test_bad_units_and_unknown_model_never_switch_conventions(spectrum):
    model = shifted(spectrum)
    model["model"] = "unknown"
    with pytest.raises(ValueError, match="model"):
        xray_emissivity(model, 1e6, 1.0, 1.0, metallicity=0.1)
    with pytest.raises(ValueError, match="model"):
        XRayBands(model, metallicity_field="Z", hardness=None)
    with h5py.File(spectrum, "r+") as f:
        f["E"].attrs["units"] = "eV"
    with pytest.raises(ValueError, match="units"):
        shifted(spectrum)
