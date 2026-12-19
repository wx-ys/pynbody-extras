"""A single replayable measurement in a common reversible frame."""

import numpy as np
import pynbody
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import AngMomVec, RadialTransport, SelfBinding, SpinProfile
from pynbodyext.transforms import ShiftPosTo, ShiftVelTo


def test_joint_galaxy_pipeline_replays_and_restores_the_frame():
    require_native()
    sim = pynbody.new(star=2, gas=4, dm=2)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["mass"][:] = 1e7
    sim.star["pos"][:] = [[1, 0, 0], [-1, 0, 0]]
    sim.star["vel"][:] = [[0, 20, 0], [0, -20, 0]]
    sim.gas["pos"][:] = [[2, 0, 0], [-2, 0, 0], [4, 0, 0], [-4, 0, 0]]
    sim.gas["vel"][:] = [[1, 10, 0], [-1, -10, 0], [-2, -10, 0], [2, 10, 0]]
    sim.gas["temp"] = SimArray([1e4, 1e4, 1e5, 1e5], "K")
    sim.gas["Z"] = SimArray([0.01, 0.01, 0.02, 0.02], "1")
    sim.dm["pos"][:] = [[0, 3, 0], [0, -3, 0]]
    sim.dm["vel"][:] = [[0, 0, 7], [0, 0, -7]]
    sim["pos"][:] += np.array([10.0, -40.0, 20.0])
    sim["vel"][:] += np.array([30.0, 100.0, 50.0])
    initial_pos, initial_vel = sim["pos"].copy(), sim["vel"].copy()

    stars = AngMomVec().filter(FamilyFilter("star"))
    gas = FamilyFilter("gas")
    edges = [0, 3, 6]
    calc = Pipeline(
        {
            "gas": SpinProfile(stars, component=gas, bins=Bin1D("r", edges=edges, include_rightmost=False)),
            "halo": SpinProfile(stars, component=FamilyFilter("dm")),
            "flows": RadialTransport(edges, temperature_cuts=[1e5], metal_fraction_field="Z").filter(gas),
            "energy": SelfBinding(method="direct"),
        }
    ).transform(ShiftPosTo("com").then(ShiftVelTo("com")))
    store = InMemoryResultStore()
    first = calc.run(sim, store=store)
    np.testing.assert_array_equal(sim["pos"], initial_pos)
    np.testing.assert_array_equal(sim["vel"], initial_vel)
    cached = CalculatorBase.from_key(calc.signature_key).run(sim, store=store)
    assert cached.from_store and first.store_ref == cached.store_ref
    result = cached.value
    np.testing.assert_allclose(result["gas"]["angle_deg"], [0, 180])
    np.testing.assert_allclose(result["gas"]["retrograde_fraction"], [0, 1])
    np.testing.assert_allclose(result["halo"]["angle_deg"], 90)
    mass = result["flows"]["mass_flux"]
    metals = result["flows"]["metal_mass_flux"]
    assert mass[0, 0] > 0 and mass[1, 1] < 0
    np.testing.assert_allclose(metals, np.asarray(mass) * [0.01, 0.02])
    np.testing.assert_allclose(result["energy"]["kinetic"].in_units("Msol km^2 s^-2"), 654e7)
