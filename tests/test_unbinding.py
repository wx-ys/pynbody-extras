"""Independent particle energies for an isolated candidate."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, InMemoryResultStore
from pynbodyext.properties.unbinding import IterativeUnbinding

G = units.G.in_units("kpc km^2 s^-2 Msol^-1")


@pytest.fixture
def core():
    s = pynbody.new(dm=4)
    s["pos"].units, s["mass"].units, s["vel"].units = "kpc", "Msol", "km s^-1"
    s["x"][:] = [-0.5, 0.5, 10, 100]
    s["mass"][:] = np.array([1, 1, 0.001, 0.001]) * 1e10
    s["vx"][:] = [0, 0, 0, 1000]
    return s


@pytest.mark.parametrize("method", ["tree", "direct"])
def test_recomputes_potential_and_bulk_in_surviving_core(core, method):
    require_native()
    calc = IterativeUnbinding(method=method, threads=1)
    for boost in (0.0, 1e14):
        core["vx"][:] += boost
        store = InMemoryResultStore()
        out = CalculatorBase.from_key(calc.signature_key).run(core, store=store).value
        assert calc.run(core, store=store).from_store
        assert out["iterations"] == 2 and out["converged"]
        np.testing.assert_array_equal(out["bound"], [True, True, True, False])
        np.testing.assert_array_equal(out["removed_at"], [0, 0, 0, 1])
        x, m = np.asarray(core["x"]), np.asarray(core["mass"])
        for i, n in enumerate([3, 3, 3, 4]):
            phi = -G * sum(m[j] / abs(x[i] - x[j]) for j in range(n) if j != i)
            kinetic = 0 if n == 3 else 0.5 * (1000 - 1000 * m[3] / m.sum()) ** 2
            assert float(out["specific_energy"].in_units("km^2 s^-2")[i]) == pytest.approx(phi + kinetic, rel=2e-13)
    assert not IterativeUnbinding(max_iterations=1)(core)["converged"]


def test_massless_tracer_excluded_from_core_and_diagnostics(core):
    require_native()
    core["mass"][3] = 0
    core["pos"][3] = core["pos"][0]
    out = IterativeUnbinding()(core)
    assert out["iterations"] == 1 and out["converged"]
    assert np.isnan(out["specific_energy"][3])
    np.testing.assert_array_equal(out["removed_at"], [0, 0, 0, -1])
    assert float(out["bound_mass"]) == pytest.approx(2.001e10)


def test_full_specific_potential_no_half_and_thermal_energy():
    require_native()
    s = pynbody.new(gas=1, dm=1)
    s["pos"] = SimArray([[0.0, 0, 0], [0.0, 0, 0]], "kpc")
    s["mass"] = SimArray([1e10, 1e10], "Msol")
    v = np.sqrt(1.5 * G * 1e10)
    s["vel"] = SimArray([[v, 0, 0], [-v, 0, 0]], "km s^-1")
    s.gas["u"] = SimArray([G * 1e10], "km^2 s^-2")
    with pytest.raises(ValueError, match="softening"):
        IterativeUnbinding()(s)
    cold = IterativeUnbinding(softening="1000 pc")(s)
    assert cold["bound"].all()
    hot = IterativeUnbinding(softening=1, thermal_field="u")(s)
    assert hot["converged"] and not hot["bound"].any()
    np.testing.assert_array_equal(hot["removed_at"], [1, 2])
    assert hot["specific_energy"][1] == 0


@pytest.mark.parametrize(
    "opts", [{"max_iterations": 0}, {"max_iterations": True}, {"theta": 1}, {"method": "other"}, {"softening": -1}]
)
def test_invalid_recipe(core, opts):
    with pytest.raises(ValueError):
        IterativeUnbinding(**opts)(core)
