"""Physical weights, unit conversions and numerical precision of migrated measurements."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, ValueCodec
from pynbodyext.properties import (
    AbundanceProfile,
    FreeFallProfile,
    HaloEquilibrium,
    ProjectedKinematics,
    SpectroscopicTemperature,
    StarFormationRate,
)


def _plane():
    return Bin1D("x", edges=[-1, 1, 2]) @ Bin1D("y", edges=[-1, 1])


@pytest.fixture
def gas():
    sim = pynbody.new(gas=2)
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"].units = "kpc"
    sim["vel"].units = "km s^-1"
    sim["mass"] = SimArray([1.0, 1.0], "Msol")
    sim["sfr"] = SimArray([1.0, 3.0], "Msol h^-1 yr^-1")
    return sim


def test_abundance_weight_survives_detachment_from_comoving_snapshot(gas):
    gas["O"] = np.array([0.1, 0.2])
    gas["H"] = np.array([0.5, 0.5])
    axis = Bin1D("r", edges=[0, 1, 2])
    chem = axis.queries.abundance("O", "H", weight_field="sfr")
    data = axis.select(chem.weight, chem.number_ratio)(gas)
    np.testing.assert_allclose(data[chem.weight].in_units("Msol yr^-1"), [16, 0])
    assert data[chem.number_ratio][0] == pytest.approx(0.35 * 1.008 / 15.999)
    integrated = AbundanceProfile("O", "H", weight_field="sfr")(gas)
    assert integrated["weight"].in_units("Msol yr^-1") == pytest.approx(16.0)


def test_kinematic_weight_survives_detachment_from_comoving_snapshot(gas):
    gas["vz"][:] = [1, 5]
    plane = _plane()
    q = plane.queries.kinematics(weight_field="sfr")
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(plane.select(*q.required)(gas)))
    post = saved.kinematics(weight_field="sfr")
    legacy = ProjectedKinematics(plane, weight_field="sfr")(gas)
    for weight in (saved[q.weight], post.weight, legacy["weight"]):
        np.testing.assert_allclose(weight.in_units("Msol yr^-1"), [[16], [0]])
    assert post.velocity[0, 0] == pytest.approx(4.0)


@pytest.mark.parametrize("shift", [0.0, np.spacing(300.0)])
def test_spectroscopic_dispersion_resolves_a_cold_stream(gas, shift):
    gas["rho"] = SimArray([1.0, 1.0], "Msol kpc^-3")
    gas["temp"] = SimArray([1e7, 1e7], "K")
    for name in ("ne", "nH"):
        gas[name] = SimArray([0.1, 0.1], "cm^-3")
    gas["vz"][:] = [300.0, 300.0 + shift]
    plane = _plane()
    query = plane.queries.spectroscopy(min_temperature=1e6)
    legacy = SpectroscopicTemperature(plane, min_temperature=1e6)(gas)
    for sigma in (plane(gas)[query.dispersion], legacy["dispersion"]):
        # Two equal populations have exactly half the line separation as dispersion.
        np.testing.assert_allclose(sigma.in_units("km s^-1"), [[shift / 2], [np.nan]], atol=0)


@pytest.fixture
def single_precision(gas):
    del gas["pos"]
    gas["pos"] = SimArray(np.array([[1, 2, 0], [0, 0, 0]], dtype=np.float32), "kpc")
    gas["rho"] = SimArray([1.0, 1.0], "Msol kpc^-3")
    gas["u"] = SimArray([1.0, 1.0], "km^2 s^-2")
    return gas


def test_spherical_shell_has_one_membership_at_a_float32_tie(single_precision):
    gas = single_precision
    boundary = float(gas["r"][0])
    edges = [0, boundary, 2 * boundary]
    grid = Bin1D("r", edges=edges, include_rightmost=False)(gas)
    q = grid.queries.equilibrium(cosmic_baryon_fraction=0.2)
    legacy = HaloEquilibrium(edges, cosmic_baryon_fraction=0.2)(gas)
    for name, expected in (("gas_mass", [1, 1]), ("enclosed_gas_mass", [1, 2]), ("enclosed_mass", [1, 2])):
        np.testing.assert_array_equal(grid[getattr(q, name)], expected)
        np.testing.assert_array_equal(legacy[name], expected)


@pytest.mark.parametrize(("boundary", "mass"), [("strict", 1), ("inclusive", 2)])
def test_free_fall_resolves_the_same_midpoint_tie_as_r(single_precision, boundary, mass):
    gas = single_precision
    edges = [0, 2 * float(gas["r"][0])]
    grid = Bin1D("r", edges=edges, include_rightmost=False)(gas)
    q = grid.queries.free_fall(boundary=boundary)
    np.testing.assert_array_equal(grid[q.enclosed_mass], [mass])
    np.testing.assert_array_equal(FreeFallProfile(edges, boundary=boundary)(gas)["enclosed_mass"], [mass])


def test_shells_convert_equivalent_r_units_but_reject_unrelated_fields(gas):
    gas["x"][:] = [1.0, 2.0]
    gas["r"] = SimArray([1000.0, 2000.0], "pc")
    axis = Bin1D("r", edges=[0, 3000], include_rightmost=False)
    q = axis.queries.free_fall()
    np.testing.assert_array_equal(axis(gas)[q.enclosed_mass], [1])
    gas["r"][:] = [100.0, 200.0]
    with pytest.raises(ValueError, match="position"):
        _ = axis(gas)[q.enclosed_mass]


def test_lensing_never_loses_a_float32_core_at_a_float64_cut(single_precision):
    gas = single_precision
    inner = float(np.nextafter(float(gas["rxy"][0]), np.inf))
    grid = Bin1D("rxy", edges=[inner, 3.0])(gas)
    q = grid.queries.lensing(1.0)
    np.testing.assert_array_equal(grid[q.annular_mass], [0])
    np.testing.assert_array_equal(grid[q.enclosed_mass], [2])


def test_recent_rate_keeps_the_lower_endpoint_after_time_subtraction():
    stars = pynbody.new(star=3)
    stars["pos"].units = "kpc"
    stars["massform"] = SimArray([0.95e9, 1.90e9, 3.80e9], "Msol")
    stars["tform"] = SimArray([50.0, 49.999, -1.0], "Myr")
    plan = Bin1D("rxy", edges=[0, 1])
    q = plan.queries.star_formation(window=0.95, now=1.0)
    np.testing.assert_allclose(plan(stars)[q.sfr].in_units("Msol yr^-1"), [1.0])
    assert StarFormationRate(0.95, now=1.0)(stars).in_units("Msol yr^-1") == pytest.approx(1.0)


def test_narrow_ring_surface_density_uses_its_actual_width(gas):
    lo, hi = 100.0, 100.0 + 1e-10
    gas["x"][:] = lo
    grid = Bin1D("rxy", edges=[lo, hi])(gas)
    q = grid.queries.star_formation()
    expected = 2 / (np.pi * (hi - lo) * (hi + lo))
    np.testing.assert_allclose(grid[q.gas_surface_density].in_units("Msol kpc^-2"), [expected], rtol=1e-13)
