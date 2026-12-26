"""Unit, mask and invariance regressions for independent measurements."""

import inspect

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.extensions.field_posts.coverage import ColumnCoverage
from pynbodyext.kernels.coverage import covering_fraction
from pynbodyext.properties import (
    DehnenBar,
    PlanarTransport,
    ProjectedKinematics,
    RadiusAtSurfaceDensity,
    SpectroscopicTemperature,
    VolumeDensity,
    gas_aperture,
    power_spectrum,
    velocity_spectrum,
)


def _stars(radii, mass):
    sim = pynbody.new(star=len(radii))
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["x"][:] = radii
    sim["mass"][:] = mass
    return sim


@pytest.mark.parametrize("outer,inner", [(1.0, 2.0), (2.0, -1.0), (np.inf, 0.0)])
def test_volume_density_requires_finite_increasing_radii(outer, inner):
    with pytest.raises(ValueError, match="rmin"):
        VolumeDensity(outer, inner)(_stars([1, 3], [1, 1]))


@pytest.mark.parametrize("radius,mass,eps", [(2.0, 1.0, 2.5), (3.0, 1.0, 0.01), (2.12345, 1.0e-15, 0.01)])
def test_total_density_crossing_is_scale_independent(radius, mass, eps):
    sim = _stars([1, 3], [mass, 0])
    actual = RadiusAtSurfaceDensity(mass / (np.pi * radius**2), mode="total", eps=eps)(sim)
    assert float(actual.in_units("kpc")) == pytest.approx(radius, rel=1.0e-11)


def test_zero_radius_does_not_fake_a_density_crossing():
    sim = _stars([0, 3], [1, 0])
    actual = RadiusAtSurfaceDensity(1e6 / np.pi, mode="total")(sim)
    assert float(actual.in_units("kpc")) == pytest.approx(0.001)


def test_spectroscopic_shells_document_and_apply_position_units():
    sim = pynbody.new(gas=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "pc", "km s^-1", "g"
    sim["x"][:] = 500
    sim["mass"][:] = 1
    sim["rho"] = SimArray([1.0], "g cm^-3")
    sim["temp"] = SimArray([1.0e7], "K")
    sim["ne"] = SimArray([1.0], "cm^-3")
    sim["nH"] = SimArray([1.0], "cm^-3")

    def count(edges):
        result = SpectroscopicTemperature(radial_edges=edges, min_temperature=1e6)(sim)
        return int(result["count"].sum())

    assert count([0, 2]) == 0
    assert count([0, "2 kpc"]) == 1
    parameter = inspect.getdoc(SpectroscopicTemperature).split("radial_edges :", 1)[1].split("temperature_cuts :", 1)[0]
    assert "position units" in parameter


@pytest.mark.parametrize("dynamic", [False, True])
def test_projected_radii_reject_missing_entries(dynamic):
    grid = Bin1D("x", -4, 4, 2) @ Bin1D("y", -4, 4, 2)
    missing = np.ma.array([1.0, 2.0], mask=[False, True])
    with pytest.raises(ValueError, match="masked"):
        ProjectedKinematics(grid, apertures=(lambda sim: missing) if dynamic else missing)(_stars([1, 3], [1, 1]))


def test_dehnen_fft_half_cell_roundoff_stays_on_sixteen_cell_grid():
    radii = np.arange(1.0, 102.0)
    phi = -np.pi / 16 - 1.0e-8
    sim = _stars(radii * np.cos(phi), np.ones(101))
    sim["y"][:] = radii * np.sin(phi)
    disc = DehnenBar(min_bin_particles=101, diagnostics=True)(sim).disc
    np.testing.assert_allclose(disc["angle"][:, 0], 15 * np.pi / 8)


def test_planar_transport_promotes_physical_product_before_conversion():
    sim = pynbody.new(gas=1)
    for key, column, unit in (
        ("pos", [[0, 0, 1]], "kpc"),
        ("vel", [[0, 0, 1.0e5]], "m s^-1"),
        ("mass", [2.0e35], "kg"),
    ):
        del sim[key]
        sim[key] = SimArray(np.array(column, dtype=np.float32), unit)
    flux = PlanarTransport([0, 2])(sim)["mass_flux"]
    expected = float(sim["mass"][0]) * 1.0e5 / 2
    np.testing.assert_allclose(flux.in_units("kg m s^-1 kpc^-1"), expected, rtol=1.0e-6)


def test_fft_removes_large_constant_without_mutating_source():
    values = np.array([1.0e16, 1.0e16 + 2])
    grid = {"axes": ("x",), "edges": ([0, 1, 2],), "values": values}
    np.testing.assert_allclose(power_spectrum(grid)["variance"], [0, 1])
    np.testing.assert_array_equal(values, [1.0e16, 1.0e16 + 2])


@pytest.mark.parametrize(
    "box,edges", [([SimArray(2000.0, "pc")] * 3, [0, 1, 5]), (2, [SimArray(x, "pc^-1") for x in (0, 0.001, 0.005)])]
)
def test_velocity_spectrum_converts_each_scalar_quantity(box, edges):
    v = np.zeros((2, 2, 2, 3))
    v[1, :, :, 0] = 1.0
    np.testing.assert_allclose(velocity_spectrum(v, box, edges)["energy"], [0, 0.125])


@pytest.mark.parametrize("entry", ["post", "kernel", "aperture"])
def test_missing_mask_data_never_counts_as_observed_area(entry):
    grid = {
        "x_edges": SimArray([0, 1], "kpc"),
        "y_edges": SimArray([0, 1], "kpc"),
        "pixel_area": SimArray([[1.0]], "kpc^2"),
        "compton_y": SimArray([[1.0]], "1"),
        "column_density": SimArray([[1.0]], "cm^-2"),
    }
    mask = np.ma.array([[True]], mask=[[True]])
    with pytest.raises(ValueError, match="mask"):
        if entry == "post":
            ColumnCoverage(1, [0, 2], mask=mask)
        elif entry == "kernel":
            covering_fraction(grid, 1, [0, 2], mask=mask)
        else:
            gas_aperture(grid, 2, mask=mask)
