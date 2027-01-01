"""A physical formation window must select the same stars independently of batch size."""

import numpy as np
import pynbody
import pytest
from pynbody.analysis import cosmology
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.properties import StarFormationHistory, StarFormationRate


def stars(n):
    sim = pynbody.new(star=n)
    sim.properties.update(omegaM0=0.3, omegaL0=0.7, h=0.7, a=1.0)
    sim["mass"] = SimArray(np.full(n, 1.0e8), "Msol")
    sim["massform"] = SimArray(np.full(n, 1.0e8), "Msol")
    return sim


@pytest.mark.parametrize("n", [1, 1000, 1001, 2048])
def test_formation_boundary_does_not_move_when_adding_old_stars(n):
    sim = stars(n)
    sim["aform"] = SimArray(np.r_[0.8, np.full(n - 1, 0.2)], "1")
    at_cut = cosmology.age(sim, z=1 / 0.8 - 1, unit="Gyr")
    now = at_cut + 0.1
    rate = StarFormationRate("100 Myr", now=now)
    history = StarFormationHistory([0, at_cut, now], now=now, windows=["100 Myr"])
    assert float(rate(sim)) == pytest.approx(1)
    detached = CalculatorBase.from_key(history.signature_key)(sim)
    np.testing.assert_array_equal(detached["count"], [n - 1, 1])
    np.testing.assert_allclose(detached["recent_sfr"], [1])


def test_positive_early_formation_scales_keep_the_scalar_age_domain():
    sim = stars(1200)
    sim["aform"] = SimArray(np.r_[1e-4, np.full(1198, 0.2), -1.0], "1")
    now = cosmology.age(sim)
    age = cosmology.age(sim, z=9999.0)
    result = StarFormationHistory([0, 2 * age, now], now=now)(sim)
    np.testing.assert_array_equal(result["count"], [1, 1198])


def test_unique_scale_factor_conversion_uses_one_scalar_call_per_epoch(monkeypatch):
    sim = stars(1200)
    sim["aform"] = SimArray(np.tile([0.5, 0.25, -1.0, 0.0], 300), "1")
    called = []

    def age(snapshot, z, unit):
        assert np.ndim(z) == 0 and unit == "Gyr"
        called.append(z)
        return 1 / (1 + z)

    monkeypatch.setattr(cosmology, "age", age)
    assert StarFormationRate("1 Gyr", now=1.0)(sim) == pytest.approx(60.0)
    assert sorted(called) == [1.0, 3.0]


def test_mask_wrapping_does_not_turn_megayears_into_gigayears():
    sim = stars(3)
    sim["tform"] = SimArray([0.9, 0.95, 1.0], "Gyr")
    window = np.ma.array(SimArray(100.0, "Myr"), mask=False)
    now = np.ma.array(SimArray(1000.0, "Myr"), mask=False)
    plan = StarFormationRate(window, now=now)
    for node in (plan, CalculatorBase.from_key(plan.signature_key)):
        assert float(node(sim)) == pytest.approx(3.0)
    history = StarFormationHistory([0, 1], now=now, windows=[window])
    np.testing.assert_allclose(history(sim)["recent_sfr"], [3.0])


@pytest.mark.parametrize("key", ["window", "now"])
@pytest.mark.parametrize("hidden", [1.0, 1.5])
def test_hidden_times_are_not_measurement_parameters(key, hidden):
    sim = stars(1)
    sim["tform"] = SimArray([0.98], "Gyr")
    options = {"now": 1.0, "window": 0.1}
    options[key] = np.ma.array(SimArray(hidden, "Gyr"), mask=True)
    with pytest.raises(ValueError, match="mask"):
        StarFormationRate(**options)(sim)


def test_masked_snapshot_time_cannot_be_used_as_a_clock():
    sim = stars(1)
    sim["tform"] = SimArray([0.98], "Gyr")
    sim.properties["time"] = np.ma.array(SimArray(1.0, "Gyr"), mask=True)
    with pytest.raises(ValueError, match="mask"):
        StarFormationRate()(sim)


def test_explicit_time_and_wrapped_snapshot_clock_take_precedence(monkeypatch):
    sim = stars(2)
    sim["aform"] = SimArray([0.01, 0.2], "1")
    sim["tform"] = SimArray([950.0, 200.0], "Myr")
    sim.properties["time"] = np.ma.array(SimArray(1000.0, "Myr"), mask=False)

    def no_conversion(*args, **kwargs):
        pytest.fail("Explicit tform must bypass scale-factor conversion")

    monkeypatch.setattr(cosmology, "age", no_conversion)
    assert float(StarFormationRate("100 Myr")(sim)) == pytest.approx(1.0)
