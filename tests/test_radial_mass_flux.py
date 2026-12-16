"""Instantaneous mass flow in the active particle frame."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit, UnitsException

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.core.calculate.store import InMemoryResultStore
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParamSum, RadialMassFlux
from pynbodyext.transforms import ShiftVelTo


@pytest.fixture
def particles():
    sim = pynbody.new(gas=6, dm=1)
    sim["pos"].units = "kpc"
    sim["vel"].units = "kpc Gyr^-1"
    sim["mass"].units = "Msol"
    gas = sim.gas
    gas["pos"][:] = [[0, 0, 0], [1, 0, 0], [0, -2, 0], [1.2, 1.6, 0], [3, 0, 0], [0.5, 0, 0]]
    gas["vel"][:] = [[80, 0, 0], [3, 50, 0], [0, 4, 0], [6, 8, 12], [40, 0, 0], [2, 0, 0]]
    gas["mass"][:] = [9, 2, 3, 1, 400, 7]
    sim.dm["pos"][:] = [1, 0, 0]
    sim.dm["vel"][:] = [10, 0, 0]
    sim.dm["mass"][:] = 10
    return sim


def test_signed_flow_uses_spherical_projection_and_half_open_shell(particles):
    # Within [1, 3) the radial speeds are +3, -4 and +10, with masses 2, 3 and 1.
    flows = (
        Pipeline(
            {
                direction: RadialMassFlux("1000 pc", "3 kpc", direction=direction).filter(FamilyFilter("gas"))
                for direction in ("inflow", "outflow", "net")
            }
        )
        .run(particles)
        .value
    )
    for direction, expected in {"inflow": -6, "outflow": 8, "net": 2}.items():
        rate = flows[direction]
        assert isinstance(rate, SimArray) and rate.shape == ()
        assert rate.units == Unit("Msol yr^-1")
        assert float(rate.in_units("Msol Gyr^-1")) == pytest.approx(expected)
    assert float(RadialMassFlux(1, 3)(particles).in_units("Msol Gyr^-1")) == pytest.approx(52)


def test_zero_radius_empty_shell_and_speed_threshold(particles):
    with np.errstate(divide="raise", invalid="raise"):
        assert float(RadialMassFlux(0, 1)(particles).in_units("Msol Gyr^-1")) == pytest.approx(14)
    empty = RadialMassFlux(4, 5)(particles)
    assert empty.units == Unit("Msol yr^-1") and float(empty) == 0
    # Cut on |v_r|, including the threshold. The fast tangential component at r=1 is irrelevant.
    assert float(RadialMassFlux(1, 3, vmin=4)(particles.gas).in_units("Msol Gyr^-1")) == pytest.approx(-1)
    fast = RadialMassFlux(1, 3, vmin="5 km s^-1")(particles.gas)
    assert float(fast.in_units("Msol Gyr^-1")) == pytest.approx(5)


def test_unsigned_speed_cut_does_not_reverse_inflow(particles):
    slow = RadialMassFlux(1, 3, direction="inflow", vmin=np.uint64(4))
    assert float(slow(particles.gas).in_units("Msol Gyr^-1")) == pytest.approx(-6)


def test_negative_mass_cannot_change_the_sign_of_outflow(particles):
    particles.gas["mass"][1] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        RadialMassFlux(1, 3, direction="outflow")(particles)


def test_dynamic_radius_and_family_mass_field_survive_recipe_and_store(particles):
    particles.gas["metal_mass"] = SimArray([0, 0.5, 0.25, 0, 0, 0], "Msol")
    particles.gas["length"] = SimArray([500.0] * 6, "pc")
    calc = RadialMassFlux(1, ParamSum("length"), mass_field="metal_mass").filter(FamilyFilter("gas"))
    rebuilt = CalculatorBase.from_key(calc.signature_key)
    assert rebuilt.signature_key == calc.signature_key
    store = InMemoryResultStore()
    first = calc.run(particles, store=store)
    hit = rebuilt.run(particles, store=store)
    assert hit.from_store and hit.store_ref == first.store_ref
    assert float(hit.value.in_units("Msol Gyr^-1")) == pytest.approx(0.25)


def test_velocity_frame_is_explicit_and_restored(particles):
    before = particles["vel"].copy()
    flux = RadialMassFlux(1, 3, direction="outflow")
    shifted = flux.transform(ShiftVelTo(np.array([3.0, 0.0, 0.0])))
    rates = Pipeline({"shifted": shifted, "original": flux})(particles.gas)
    assert float(rates["shifted"].in_units("Msol Gyr^-1")) == pytest.approx(4.1)
    assert float(rates["original"].in_units("Msol Gyr^-1")) == pytest.approx(8)
    np.testing.assert_array_equal(particles["vel"], before)


def test_cosmological_units_are_resolved_before_detaching_the_result(particles):
    particles.properties.update(a=0.5, h=0.25)
    particles["pos"].units = "kpc a h^-1"
    particles["mass"].units = "Msol h^-1"
    rate = RadialMassFlux("2 kpc", "6 kpc")(particles.gas)
    assert float(rate.in_units("Msol Gyr^-1")) == pytest.approx(4)


@pytest.mark.parametrize("inner, outer", [(-1, 3), (2, 2), (3, 2), (np.nan, 1), (1, np.inf)])
def test_invalid_bounds_fail_before_division(particles, inner, outer):
    with pytest.raises(ValueError, match="rmin.*rmax"):
        RadialMassFlux(inner, outer)(particles)


@pytest.mark.parametrize("vmin", [-1, np.nan, np.inf])
def test_invalid_speed_cut(particles, vmin):
    with pytest.raises(ValueError, match="vmin"):
        RadialMassFlux(1, 3, vmin=vmin)(particles)


def test_invalid_direction_or_mass_field(particles):
    with pytest.raises(ValueError, match="direction"):
        RadialMassFlux(1, 3, direction="both")(particles)
    with pytest.raises(ValueError, match="mass_field"):
        RadialMassFlux(1, 3, mass_field="vel")(particles)
    with pytest.raises(UnitsException):
        RadialMassFlux(1, 3, mass_field="x")(particles)


@pytest.mark.parametrize("field", ["mass", "pos", "vel"])
def test_nonfinite_data_cannot_silently_disappear_in_a_cut(particles, field):
    particles.gas[field][1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        RadialMassFlux(1, 3, direction="outflow")(particles)


def test_gadget_indexed_view_agrees_with_pynbody_radial_velocities(subfind):
    # Check the unit conversions on real cosmological data in its original frame.
    gas = subfind.gas[np.arange(0, 1024, 2)]
    radius = np.asarray(gas["r"].in_units("kpc"))
    vr = np.asarray(gas["vr"].in_units("kpc yr^-1"))
    mass = np.asarray(gas["mass"].in_units("Msol"))
    inner, outer = np.percentile(radius, [25, 75])
    shell = (radius >= inner) & (radius < outer) & (vr > 0)
    assert shell.any()
    expected = np.sum(mass[shell] * vr[shell]) / (outer - inner)
    measured = RadialMassFlux(f"{inner} kpc", f"{outer} kpc", direction="outflow")(gas)
    assert float(measured) == pytest.approx(expected, rel=1e-6)
