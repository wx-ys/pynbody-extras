"""Physical and angular observables with an independent Einstein-de Sitter limit."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import GasProjection, XRayBands, column_density_distribution, xray_band_table
from pynbodyext.properties.observation import (
    XRayObservation,
    absorption_path,
    observation_geometry,
    survey_volume,
    xray_observation,
)

EDS = {"h": 0.7, "omegaM0": 1.0, "omegaL0": 0.0}


def test_background_geometry_and_explicit_distances_and_scale():
    sim = pynbody.new(gas=1)
    sim.properties.update(EDS)
    geo = observation_geometry(1.0, cosmology=sim)
    chi = 2 * 299792.458 / 70 * (1 - 1 / np.sqrt(2))
    np.testing.assert_allclose(geo["luminosity_distance"].in_units("Mpc"), 2 * chi)
    np.testing.assert_allclose(geo["angular_diameter_distance"].in_units("Mpc"), chi / 2)
    for choice in ["luminosity_distance", "angular_diameter_distance", "angular_scale"]:
        other = observation_geometry(1.0, **{choice: geo[choice]})
        for key, value in geo.items():
            np.testing.assert_allclose(other[key], value)
    np.testing.assert_allclose(
        observation_geometry(0.0, luminosity_distance="20 kpc")["angular_diameter_distance"], 0.02
    )


def test_absorption_path_coverage_counts_and_survey_volume():
    z = np.array([0.5, 1.0, 2.0])
    path = absorption_path(0, z, cosmology=EDS, coverage=[0.5, 1, 0])
    dx = 2 / 3 * ((1 + z) ** 1.5 - 1)
    np.testing.assert_allclose(path["full_delta_x"], dx)
    np.testing.assert_allclose(path["delta_x"], dx * [0.5, 1, 0])
    out = column_density_distribution([1, 2, np.nan], [1, 2], delta_x=path["delta_x"])
    assert out["path"] == pytest.approx(0.5 * dx[0] + dx[1])
    chi = 2 * 299792.458 / 70 * (1 - 1 / np.sqrt(1 + z))
    vol = survey_volume(z[0], z[1], "1 deg^2", cosmology=EDS)
    np.testing.assert_allclose(vol.in_units("Mpc^3"), np.diff(chi[:2] ** 3)[0] / 3 * (np.pi / 180) ** 2)


@pytest.fixture
def gas():
    snap = pynbody.new(gas=3)
    snap["vel"].units = "km s^-1"
    snap["pos"] = SimArray([[0.0, 0, 0], [1.0, 0, 0], [4.0, 0, 0]], "kpc")
    for key, unit in {"mass": "g", "rho": "g cm^-3", "temp": "1e6 K", "ne": "cm^-3", "nH": "cm^-3"}.items():
        snap[key] = SimArray(np.ones(3), unit)
    return snap


def model(z):
    return xray_band_table([1e6, 1e7], [0.5, 4, 16], [[1, 1], [1, 1]], redshift=z)


def test_photon_and_energy_maps_match_total_and_leave_intrinsic_signals_alone(gas):
    bins = Bin1D("x", edges=[-0.5, 0.5, 1.5, 6.5]) @ Bin1D("y", edges=[-1, 1])
    geo = observation_geometry(1, luminosity_distance="400 Mpc")
    original = XRayBands(model(1), bins=bins)
    node = XRayObservation(
        geo, source=original, aperture="1 kpc", effective_area={"soft": "2 cm^2", "hard": 1}, exposure="3 s"
    )
    recipe = Pipeline({"obs": node, "source_data": original, "gas": GasProjection(bins)})
    codec = ValueCodec(portable_only=True)
    out = codec.decode(codec.encode(CalculatorBase.from_key(recipe.signature_key)(gas)))
    data = out["obs"]
    total = xray_observation(XRayBands(model(1))(gas), geo)
    np.testing.assert_allclose(out["gas"]["compton_y"], GasProjection(bins)(gas)["compton_y"])
    area = np.asarray(data["pixel_solid_angle"].in_units("arcsec^2"))
    np.testing.assert_allclose(area[:, 0], [2, 2, 10] * np.array((180 * 3600 / np.pi / 1e5) ** 2))
    for band, scale in data["bands"].items():
        before = out["source_data"]["bands"][band]
        for name, key, multiplier in [("energy", "luminosity", 1), ("photon", "photon_luminosity", 2)]:
            flux = np.asarray(before[key]) * multiplier / (4 * np.pi * units.Unit("400 Mpc").ratio("cm") ** 2)
            np.testing.assert_allclose(scale[name + "_flux"], flux)
            np.testing.assert_allclose(np.asarray(scale[name + "_surface_brightness"]) * area, flux)
            np.testing.assert_allclose(scale["total_" + name + "_flux"], total["bands"][band][name + "_flux"])
            np.testing.assert_allclose(scale["aperture_" + name + "_flux"], flux[:2].sum())
        np.testing.assert_allclose(
            scale["energy_surface_brightness"].in_units("erg s^-1 cm^-2 sr^-1"),
            np.asarray(before["surface_brightness"]) / 16,
        )
        assert "energy_flux" not in before
    soft = data["bands"]["soft"]
    np.testing.assert_allclose(soft["expected_counts"], np.asarray(soft["photon_flux"]) * 6)
    assert node.signature_key != XRayObservation(geo, source=original).signature_key


def test_nearby_photons_and_unsupported_observations(gas):
    data = XRayBands(model(0))(gas)
    geom = observation_geometry(0.0, luminosity_distance=10)
    recipe = XRayObservation(geom, source=XRayBands(model(0)))
    original = recipe.signature_key
    geom["luminosity_distance"][...] = 25.0
    assert recipe.signature_key == original
    np.testing.assert_allclose(
        recipe(gas)["bands"]["hard"]["photon_flux"],
        float(data["bands"]["hard"]["photon_luminosity"]) / (4 * np.pi * units.Unit("10 Mpc").ratio("cm") ** 2),
    )
    with pytest.raises(ValueError, match="redshift"):
        xray_observation(data, observation_geometry(1.0, luminosity_distance=10))
    with pytest.raises(ValueError, match="aperture"):
        xray_observation(data, observation_geometry(0.0, luminosity_distance=10), aperture=10)
    with pytest.raises(ValueError, match="exposure"):
        xray_observation(data, observation_geometry(0.0, luminosity_distance=10), exposure=10)


def test_aperture_offset_conditions_and_bad_response(gas):
    geo = observation_geometry(0, angular_scale="2 kpc arcsec^-1")
    bins = Bin1D("x", edges=[-0.5, 0.5, 1.5, 6.5]) @ Bin1D("y", edges=[-1, 1])
    data = XRayBands(model(0), bins=bins)(gas)
    aperture = xray_observation(data, geo, aperture="500 pc", center=SimArray([1000, 0], "pc"))
    np.testing.assert_array_equal(aperture["aperture_mask"][:, 0], [False, True, False])
    np.testing.assert_allclose(aperture["aperture_solid_angle"].in_units("arcsec^2"), 0.5)
    with pytest.raises(ValueError, match="effective_area"):
        xray_observation(data, geo, effective_area={"soft": 1}, exposure=1)
    with pytest.raises(ValueError, match="center"):
        XRayObservation(geo, source=XRayBands(model(0), bins=bins), center=1.0, aperture=1.0)
    with pytest.raises(ValueError, match="distances|Distances"):
        xray_observation(data, {**geo, "angular_diameter_distance": 2.0})


def test_thin_intervals_and_matter_free_expansion():
    vac = {**EDS, "omegaM0": 0.0, "omegaL0": 1.0}
    np.testing.assert_allclose(absorption_path(1.0, 2.0, cosmology=vac)["delta_x"], 19 / 3)
    lower = 1.0
    upper = np.nextafter(lower, np.inf)
    width = upper - lower
    np.testing.assert_allclose(
        absorption_path(lower, upper, cosmology=EDS)["delta_x"], np.sqrt(2.0) * width, rtol=1e-12
    )
    np.testing.assert_allclose(
        survey_volume(lower, upper, 1.0, cosmology=vac), width * (299792.458 / 70) ** 3, rtol=1e-12
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda: observation_geometry(0.0, cosmology=EDS),
        lambda: observation_geometry(1.0, angular_scale=-1),
        lambda: observation_geometry(1.0, angular_scale=1, luminosity_distance=10),
        lambda: observation_geometry(-1.0, luminosity_distance=1),
        lambda: observation_geometry(1.0, cosmology={**EDS, "omegaL0": 0.1}),
        lambda: observation_geometry(1.0, cosmology=EDS, luminosity_distance=1),
        lambda: absorption_path(1.0, 1.0, cosmology=EDS),
        lambda: absorption_path(0.0, 1.0, cosmology=EDS, coverage=1.1),
        lambda: survey_volume(0.0, 1.0, 4 * np.pi + 0.1, cosmology=EDS),
    ],
)
def test_invalid_geometry(call):
    with pytest.raises(ValueError):
        call()
