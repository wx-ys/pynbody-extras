"""Angular momentum about a shared origin and rest frame."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import AngMomVec
from pynbodyext.properties.spin import SpinProfile, spin_angle_deg
from pynbodyext.transforms import ShiftVelTo


@pytest.fixture
def particles():
    sim = pynbody.new(gas=5, star=1, dm=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim.gas["x"][:] = [1, 2, 3, 3, 4]
    sim.gas["vy"][:] = [2, -1, 1, -1, 0]
    sim.gas["vx"][-1] = -7
    sim.gas["mass"][:] = [2, 3, 1, 1, 3]
    sim.star["pos"][:] = [1, 0, 0]
    sim.star["vel"][:] = [0, 3, 0]
    sim.star["mass"][:] = 7
    sim.dm["pos"][:] = [0, 1, 0]
    sim.dm["vel"][:] = [0, 0, 2]
    sim.dm["mass"][:] = 9
    return sim


def test_one_reference_compares_independent_components_in_the_same_frame(particles):
    stars = AngMomVec().filter(FamilyFilter("star"))
    gas = SpinProfile(stars, component=FamilyFilter("gas"))
    halo = SpinProfile(stars, component=FamilyFilter("dm"))
    before = particles["vel"].copy()
    shifted = gas.transform(ShiftVelTo(np.array([0.0, -2.0, 0.0])))
    values = Pipeline({"shifted": shifted, "gas": gas, "halo": halo})(particles)
    measured = values["gas"]
    assert measured["count"] == 5
    assert measured["mass"].shape == () and measured["mass"].units == Unit("Msol")
    assert float(measured["mass"]) == 10
    np.testing.assert_array_equal(measured["angular_momentum"], AngMomVec()(particles.gas))
    np.testing.assert_allclose(measured["specific_angular_momentum"], [0, 0, -0.2])
    assert measured["angle_deg"] == 180
    # Both counter-rotating particles count. The radial orbit remains in the denominator.
    assert measured["retrograde_fraction"] == pytest.approx(4 / 10)
    assert values["halo"]["angle_deg"] == 90
    assert values["halo"]["retrograde_fraction"] == 0
    assert values["shifted"]["angle_deg"] == 0
    np.testing.assert_array_equal(particles["vel"], before)


def test_radial_profile_keeps_empty_cancelled_and_counter_rotating_shells(particles):
    stars = AngMomVec().filter(FamilyFilter("star"))
    bins = Bin1D("r", edges=[0, 1, 2, 3, 4, 5], include_rightmost=False)
    calc = SpinProfile(stars, component=FamilyFilter("gas"), bins=bins)
    replay = CalculatorBase.from_key(calc.signature_key)
    assert replay.signature_key == calc.signature_key
    store = InMemoryResultStore()
    first = calc.run(particles, store=store)
    hit = replay.run(particles, store=store)
    assert hit.from_store and hit.store_ref == first.store_ref
    result = hit.value
    np.testing.assert_array_equal(result["count"], [0, 1, 1, 2, 1])
    np.testing.assert_array_equal(result["mass"], [0, 2, 3, 2, 3])
    np.testing.assert_allclose(result["r_min"].in_units("pc"), [0, 1000, 2000, 3000, 4000], rtol=1e-14)
    np.testing.assert_array_equal(result["r_max"], [1, 2, 3, 4, 5])
    assert result["angular_momentum"].units == Unit("Msol kpc km s^-1")
    assert result["specific_angular_momentum"].units == Unit("kpc km s^-1")
    np.testing.assert_array_equal(result["angular_momentum"][:, 2], [0, 4, -6, 0, 0])
    np.testing.assert_allclose(result["specific_angular_momentum"][:, 2], [np.nan, 2, -2, 0, 0])
    np.testing.assert_allclose(result["angle_deg"], [np.nan, 0, 180, np.nan, np.nan])
    np.testing.assert_allclose(result["retrograde_fraction"], [np.nan, 0, 1, 0.5, 0])


def test_indexed_particles_and_cosmological_units_with_inclusive_last_edge(particles):
    particles.properties.update(a=0.5, h=0.25)
    particles["pos"].units = "kpc a h^-1"
    particles["mass"].units = "Msol h^-1"
    sample = particles.gas[[0, 0, 1, 4]]
    calc = SpinProfile([0, 0, 1], bins=Bin1D("rxy", edges=[0, 2]))
    result = calc(sample)
    np.testing.assert_array_equal(result["count"], [3])
    np.testing.assert_allclose(result["r_max"], [4])
    np.testing.assert_allclose(result["mass"], [28])
    np.testing.assert_allclose(result["angular_momentum"], [[0, 0, 16]])
    np.testing.assert_allclose(result["specific_angular_momentum"], [[0, 0, 4 / 7]])
    np.testing.assert_allclose(result["retrograde_fraction"], [3 / 7])


def test_no_selected_mass_has_no_direction_or_mass_fraction(particles):
    calc = SpinProfile((1, 0, 0), component=FamilyFilter("gas"))
    particles.gas["mass"][:] = 0
    with np.errstate(divide="raise", invalid="raise"):
        for sample, count in ((particles, 5), (particles.dm, 0)):
            result = calc(sample)
            assert result["count"] == count
            assert float(result["mass"]) == 0
            np.testing.assert_array_equal(result["angular_momentum"], [0, 0, 0])
            assert np.isnan(result["specific_angular_momentum"]).all()
            assert np.isnan(result["retrograde_fraction"]) and np.isnan(result["angle_deg"])


def test_angle_uses_direction_even_for_extreme_magnitudes_and_small_turns():
    assert spin_angle_deg([1e308, 1e308, 0], [1e-300, -1e-300, 0]) == 90
    angle = spin_angle_deg([1, 0, 0], [1, 1e-12, 0])
    assert angle == pytest.approx(np.rad2deg(1e-12), rel=1e-12)
    assert get_type_hints(SpinProfile.calculate)["sim"] is pynbody.snapshot.SimSnap
    assert get_type_hints(spin_angle_deg)["return"] is float


@pytest.mark.parametrize("bad", [[0, 0, 0], [np.nan, 1, 0], [1, np.inf, 2], [1, 2], [[1, 1, 1]], [1j, 0, 1]])
def test_reference_is_a_finite_nonzero_real_vector(bad, particles):
    with pytest.raises(ValueError, match="vector"):
        spin_angle_deg([0, 1, 0], bad)
    with pytest.raises(ValueError, match="vector"):
        SpinProfile(bad)(particles)


@pytest.mark.parametrize("field, value", [("mass", -1.0), ("mass", np.inf), ("vel", np.nan), ("pos", np.nan)])
def test_nonphysical_particles_are_rejected_in_the_selected_component(particles, field, value):
    particles.gas[field][0] = value
    calc = SpinProfile((0, 0, 1), component=FamilyFilter("gas"), bins=Bin1D("r", edges=[0, 5]))
    with pytest.raises(ValueError, match="finite|nonnegative"):
        calc(particles)


@pytest.mark.parametrize("mask", [[True, False], [1] * 7])
def test_component_mask_must_match_the_current_view(particles, mask):
    with pytest.raises(ValueError, match="component"):
        SpinProfile([0, 0, 1], component=mask)(particles)


def test_only_radial_bins_of_the_active_view_can_define_a_profile(particles):
    radial = Bin1D("r", edges=[0, 2, 4])
    for bins in (radial.filter(FamilyFilter("gas")), Bin1D("x", edges=[0, 4]), radial @ Bin1D("y", edges=[0, 4])):
        with pytest.raises(ValueError, match="bins"):
            SpinProfile((0, 0, 1), bins=bins)(particles)


def test_independent_transforms_cannot_move_a_reference_or_radial_grid():
    shift = ShiftVelTo(np.array([0.0, 10.0, 0.0]))
    with pytest.raises(ValueError, match="reference"):
        SpinProfile(AngMomVec().transform(shift))
    with pytest.raises(ValueError, match="bins"):
        SpinProfile((0, 0, 1), bins=Bin1D("r", edges=[0, 5]).transform(shift, revert=False))


def test_explicit_edges_must_use_the_radial_field_units(particles):
    for axis in (Bin1D("r", edges=SimArray([0, 1500], "pc")), Bin1D("r", lows=[0], highs=SimArray([1500], "pc"))):
        with pytest.raises(ValueError, match="units"):
            SpinProfile((0, 0, 1), bins=axis)(particles.gas)
    for axis in (Bin1D("r", edges=SimArray([0, 1.5], "kpc")), Bin1D("r", vmin="0 pc", vmax="1500 pc", nbins=1)):
        result = SpinProfile((0, 0, 1), bins=axis)(particles.gas)
        np.testing.assert_allclose(result["r_max"], [1.5])
        np.testing.assert_array_equal(result["count"], [1])


def test_indexed_gadget_sample_matches_mass_weighted_specific_momenta(subfind):
    gas = subfind.gas[np.arange(0, 1024, 2)]
    mass = np.asarray(gas["mass"].in_units("Msol"), float)
    specific = np.asarray(gas["j"].in_units("kpc km s^-1"), float)
    result = SpinProfile([0, 0, 1])(gas)
    np.testing.assert_allclose(
        result["specific_angular_momentum"], np.average(specific, weights=mass, axis=0), rtol=1e-5
    )
    assert result["retrograde_fraction"] == pytest.approx(mass[specific[:, 2] < 0].sum() / mass.sum())
