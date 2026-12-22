"""The cuboid's reported volume follows the same bounds as its particle mask."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, ConstantProperty
from pynbodyext.filters import Cuboid


@pytest.fixture
def sim():
    snap = pynbody.new(dm=6)
    snap["pos"] = SimArray([[-0.5, 0, 0], [0.5, 0, 0], [1.5, 0, 0], [3.0, 0, 0], [8.5, 0, 0], [9.5, 1.5, 0]], "kpc")
    return snap


@pytest.mark.parametrize(
    ("coords", "volume"), [((-1,), 8), ((-1, -2, -3), 48), ((-1, None, -3, 2, 3), 72), ((-1, -2, -3, -1, 4, 5), 0)]
)
def test_omitted_coordinates_match_pynbody_and_survive_replay(sim, coords, volume):
    selector = Cuboid(*coords)
    signature = selector.signature_key
    expected = pynbody.filt.Cuboid(*coords)(sim)
    assert selector.volume() == selector.volume(sim) == volume
    assert selector.signature_key == signature
    replay = CalculatorBase.from_key(signature)
    np.testing.assert_array_equal(replay(sim), expected)
    assert replay.volume() == volume


def test_lengths_convert_before_subtraction_including_zero_upper_bound(sim):
    selector = Cuboid("-1 kpc", "-2000 pc", "-0.003 Mpc", "0 pc", "0.5 kpc", "1000 pc")
    assert selector.volume().in_units("kpc^3") == pytest.approx(10)
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"].units = "a kpc h^-1"
    assert selector.volume(sim) == pytest.approx(10 / 2**3)
    np.testing.assert_array_equal(selector(sim), pynbody.filt.Cuboid(-0.5, -1, -1.5, 0, 0.25, 0.5)(sim))


def test_detached_bounds_preserve_common_cosmological_factors():
    selector = Cuboid("0 kpc a h^-1", "-1000 pc a h^-1", "-2 kpc a h^-1", "3 kpc a h^-1")
    assert selector.volume().in_units("kpc^3 a^3 h^-3") == pytest.approx(24)


@pytest.mark.parametrize("upper", [(), ("1 kpc", "2000 pc a", "3 kpc h^-1")])
def test_detached_bounds_preserve_each_axis_factor(sim, upper):
    selector = Cuboid("-1 kpc", "-2 kpc a", "-3 kpc h^-1", *upper)
    volume = selector.volume()
    assert volume.in_units("kpc^3 a h^-1") == pytest.approx(48)
    sim.properties.update(a=0.5, h=0.25)
    assert selector.volume(sim) == pytest.approx(volume.in_units("kpc^3", **sim.conversion_context()))


def test_different_factors_on_the_same_axis_require_a_snapshot(sim):
    selector = Cuboid("-1 kpc", x2="2 kpc a")
    with pytest.raises(ValueError, match="sim"):
        selector.volume()
    sim.properties["a"] = 0.5
    assert selector.volume(sim) == pytest.approx(8)


def test_mixed_coordinates_need_a_position_unit_except_at_the_origin(sim):
    assert Cuboid("-1 kpc", x2=0).volume().in_units("kpc^3") == pytest.approx(4)
    mixed = Cuboid("-1 kpc", x2=2)
    with pytest.raises(ValueError, match="sim"):
        mixed.volume()
    with pytest.raises(ValueError, match="sim"):
        Cuboid("-1 kpc", -2, -3).volume()
    assert mixed.volume(sim) == pytest.approx(12)


def test_calculator_and_callable_corners_use_the_given_snapshot(sim):
    selector = Cuboid(ConstantProperty("-1 kpc"), x2=lambda snap: snap["x"][2])
    with pytest.raises(ValueError, match="require sim"):
        selector.volume()
    assert selector.volume(sim) == pytest.approx(10)
    np.testing.assert_array_equal(selector(sim), pynbody.filt.Cuboid(-1, x2=1.5)(sim))


def test_reversed_axis_crosses_the_periodic_seam_once(sim):
    sim.properties["boxsize"] = units.Unit("10000 pc")
    selector = Cuboid("8 kpc", -1, -1, "2000 pc")
    np.testing.assert_array_equal(selector(sim), [True, True, True, False, True, False])
    assert selector.volume(sim) == pytest.approx(4 * 2 * 2)
    # The opposite corner of Cuboid(1) is (-1, -1, -1) on all three axes.
    assert Cuboid(1).volume(sim) == pytest.approx(8**3)


@pytest.mark.parametrize("period", [None, 0, -1, 5, np.nan, np.inf, "invalid"])
def test_reversed_bounds_require_a_sufficient_finite_period(sim, period):
    selector = Cuboid(8, -1, -1, 2, 1, 1)
    if period is not None:
        sim.properties["boxsize"] = period
    with pytest.raises(ValueError):
        selector.volume(sim)
    with pytest.raises(ValueError):
        selector.volume()
