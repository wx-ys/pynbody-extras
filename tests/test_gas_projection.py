"""Physical pixel averages and intrinsic luminosities of optically thin gas."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.store.base import InMemoryResultStore, ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.plot.image import ImageData, resolve_type_hints
from pynbodyext.properties.observables import GasProjection, gas_projection_image
from pynbodyext.transforms import ShiftVelTo

SIGMA = 6.6524587321e-25  # cm^2
C = 2.99792458e10  # cm/s


@pytest.fixture
def particles():
    sim = pynbody.new(gas=5, dm=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "cm", "km s^-1", "g"
    gas = sim.gas
    gas["pos"][:] = [[0.25, 1, 0.25], [0.75, 1.5, 0.5], [1, 2, 0.3], [3, 7, 0.65], [5, 0.25, 0.5]]
    gas["vz"][:] = [10, -20, -4, 10, 1]
    gas["vx"][:] = [1, 3, -4, 12, 30]
    gas["mass"][:] = [4, 3, 4, 6, 1]
    gas["rho"] = SimArray([2, 3, 1, 2, 1], "g cm^-3")
    gas["ne"] = SimArray([3, 2, 1, 0, 50], "cm^-3")
    gas["nH"] = SimArray([4, 3, 2, 1, 1], "cm^-3")
    gas["temp"] = SimArray([1e6, 2e6, 3e6, 4e6, 5e6], "K")
    gas["band"] = SimArray([1, 2, 3, 4, 5], "erg cm^3 s^-1")
    return sim


def grid():
    return Bin1D("x", edges=[0, 1, 3]) @ Bin1D("y", edges=[0, 2, 6, 7])


def test_nonuniform_pixels_use_physical_volume_area_and_signed_velocity(particles):
    data = GasProjection(grid(), xray_coefficient_field="band")(particles.gas)
    assert (data["x_axis"], data["y_axis"], data["los_axis"]) == ("x", "y", "z")
    # Two particles in the first pixel, one on a shared edge, one on the last edge and one outside.
    np.testing.assert_array_equal(data["count"], [[2, 0, 0], [0, 1, 1]])
    areas = np.array([[2, 4, 1], [4, 8, 2]])
    np.testing.assert_allclose(data["pixel_area"].in_units("cm^2"), areas)
    np.testing.assert_allclose(data["optical_depth"].in_units("1"), SIGMA * np.array([[4, 0, 0], [0, 0.5, 0]]))
    y_per_K = SIGMA * 1.380649e-16 / (9.1093837015e-28 * C**2)
    np.testing.assert_allclose(data["compton_y"].in_units("1"), y_per_K * np.array([[5e6, 0, 0], [0, 1.5e6, 0]]))
    np.testing.assert_allclose(
        data["ksz_delta_t_over_t"].in_units("1"), -SIGMA / C * np.array([[1e6, 0, 0], [0, -2e5, 0]])
    )
    luminosity = np.array([[36, 0, 0], [0, 24, 0]])
    np.testing.assert_allclose(data["xray_luminosity"].in_units("erg s^-1"), luminosity)
    intensity = data["xray_surface_brightness"].in_units("erg s^-1 cm^-2 sr^-1")
    np.testing.assert_allclose(intensity, luminosity / (4 * np.pi * areas))


def test_emissivity_alone_needs_no_ionization_temperature_or_velocity(particles):
    gas = particles.gas
    expected = GasProjection(grid(), xray_coefficient_field="band")(gas)
    gas["emission"] = (gas["ne"] * gas["nH"] * gas["band"]).in_units("W m^-3")
    for field in ("ne", "nH", "temp"):
        del gas[field]
    gas["vel"][:] = np.nan
    data = GasProjection(grid(), sz=False, emissivity_field="emission")(gas)
    assert "compton_y" not in data and "ksz_delta_t_over_t" not in data and "optical_depth" not in data
    for name in ("xray_luminosity", "xray_surface_brightness"):
        np.testing.assert_allclose(data[name], expected[name])


def test_band_coefficient_alone_uses_supplied_hydrogen_and_no_temperature(particles):
    gas = particles.gas
    gas["nuclei"] = gas["nH"].in_units("m^-3")
    del gas["temp"]
    del gas["nH"]
    gas["vel"][:] = np.nan
    data = GasProjection(grid(), sz=False, hydrogen_field="nuclei", xray_coefficient_field="band")(gas)
    np.testing.assert_allclose(data["xray_luminosity"], [[36, 0, 0], [0, 24, 0]])


def test_replay_and_detached_image_preserve_cosmological_axes_and_transpose(particles):
    particles.properties.update(a=0.5, h=0.25)
    particles["pos"].units = "kpc a h^-1"
    calc = GasProjection(grid(), xray_coefficient_field="band").filter(FamilyFilter("gas"))
    replay = CalculatorBase.from_key(calc.signature_key)
    assert replay.signature_key == calc.signature_key
    store = InMemoryResultStore()
    first = calc.run(particles, store=store)
    hit = replay.run(particles, store=store)
    assert hit.from_store and hit.store_ref == first.store_ref
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(hit.value))
    np.testing.assert_allclose(data["pixel_area"].in_units("kpc^2"), [[8, 16, 4], [16, 32, 8]])
    image = gas_projection_image(data, "xray_luminosity")
    assert resolve_type_hints(gas_projection_image)["return"] is ImageData
    assert isinstance(image, ImageData) and image.shape == (3, 2)
    assert (image.x_label, image.y_label, image.label) == ("x", "y", "xray_luminosity")
    assert image.x_units == image.y_units == units.Unit("kpc")
    assert image.units == units.Unit("erg s^-1") and not image.uniform
    np.testing.assert_allclose(image.data, [[36, 0], [0, 24], [0, 0]])
    np.testing.assert_allclose(image.x_edges, [0, 2, 6])
    np.testing.assert_allclose(image.y_edges, [0, 4, 12, 14])
    np.testing.assert_allclose(
        data["xray_surface_brightness"].in_units("erg s^-1 kpc^-2 sr^-1"),
        np.array([[36 / 8, 0, 0], [0, 24 / 32, 0]]) / (4 * np.pi),
    )
    with pytest.raises(ValueError, match="map"):
        gas_projection_image(data, "x_edges")


def test_swapped_square_grid_and_indexed_particles_keep_the_same_receding_axis(particles):
    y = Bin1D("y", vmin="0 cm", vmax="4 cm", nbins=2)
    z = Bin1D("z", edges=[0, 0.4, 1])
    gas = particles.gas
    gas["electrons"] = gas["ne"].in_units("m^-3")
    gas["te"] = gas["temp"].in_units("1000 K")
    sample = gas[[2, 0, 1, 2]]
    yz = GasProjection(y @ z, electron_field="electrons", temperature_field="te")(sample)
    zy = GasProjection(z @ y)(sample)
    assert yz["los_axis"] == zy["los_axis"] == "x"
    assert "xray_luminosity" not in yz and "xray_surface_brightness" not in yz
    for name in ("compton_y", "optical_depth", "ksz_delta_t_over_t", "count"):
        np.testing.assert_allclose(yz[name], zy[name].T)
    image = gas_projection_image(yz, "ksz_delta_t_over_t")
    assert (image.x_label, image.y_label) == ("y", "z")
    np.testing.assert_allclose(image.data, -SIGMA * 1e5 / C * np.array([[6 / 0.8, -32 / 0.8], [6 / 1.2, 0]]))


def test_empty_view_has_zero_signal_and_finite_area(particles):
    with pytest.warns(UserWarning, match="no particles"):
        data = GasProjection(grid(), xray_coefficient_field="band")(particles.gas[:0])
    assert np.all(data["pixel_area"] > 0)
    for name in (
        "count",
        "compton_y",
        "ksz_delta_t_over_t",
        "optical_depth",
        "xray_luminosity",
        "xray_surface_brightness",
    ):
        np.testing.assert_array_equal(data[name], np.zeros((2, 3)))


def test_projection_requires_a_common_gas_view_and_frame(particles):
    with pytest.raises(ValueError, match="gas"):
        GasProjection(grid())(particles)
    with pytest.raises(ValueError, match="bins"):
        GasProjection(grid().filter(FamilyFilter("gas")))(particles)
    with pytest.raises(ValueError, match="bins"):
        GasProjection(grid().transform(ShiftVelTo(np.array([1, 2, 3]))))


def test_projection_rejects_ambiguous_geometry_and_mislabeled_lengths(particles):
    x = Bin1D("x", edges=[0, 1])
    for bins in (
        x,
        x @ Bin1D("r", edges=[0, 1]),
        x @ Bin1D("x", alias="other", edges=[0, 1]),
        x @ Bin1D("z", lows=[0, 2], highs=[1, 3]),
        x @ Bin1D("y", edges=SimArray([0, 1], "kpc")),
        x @ Bin1D("y", edges=[0, 1], units="kpc"),
    ):
        with pytest.raises(ValueError, match="bins|axis|units"):
            GasProjection(bins)(particles.gas)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sz": False},
        {"emissivity_field": "power", "xray_coefficient_field": "band"},
        {"emissivity_field": ""},
        {"electron_field": ""},
        {"sz": "false"},
    ],
)
def test_configuration_requires_at_least_one_unambiguous_signal(kwargs):
    with pytest.raises(ValueError):
        GasProjection(grid(), **kwargs)


def test_no_implicit_spectrum_or_abundance_conversion(particles):
    gas = particles.gas
    with pytest.raises(KeyError, match="unknown_band"):
        GasProjection(grid(), xray_coefficient_field="unknown_band")(gas)
    with pytest.raises(units.UnitsException):
        GasProjection(grid(), emissivity_field="band")(gas)
    gas["ne"].units = "1"
    with pytest.raises(units.UnitsException):
        GasProjection(grid())(gas)


@pytest.mark.parametrize("field,value", [("vz", np.inf), ("temp", -1), ("band", -1), ("rho", 0)])
def test_nonphysical_fields_are_rejected_even_outside_image(particles, field, value):
    particles.gas[field][-1] = value
    with pytest.raises(ValueError):
        GasProjection(grid(), xray_coefficient_field="band")(particles.gas)


def test_real_indexed_gas_recovers_total_volume_for_constant_emissivity(subfind):
    subfind.gas["emission"] = SimArray(np.full(len(subfind.gas), 2.0), "erg s^-1 cm^-3")
    gas = subfind.gas[np.arange(0, 1024, 2)]
    bins = Bin1D("x", nbins=4) @ Bin1D("y", nbins=3)
    data = GasProjection(bins, sz=False, emissivity_field="emission")(gas)
    volume = gas["mass"].in_units("g").astype(float) / gas["rho"].in_units("g cm^-3").astype(float)
    assert data["count"].sum() == len(gas)
    np.testing.assert_allclose(data["xray_luminosity"].sum(), 2 * volume.sum(), rtol=1e-5)
