"""A chosen mass definition should travel unchanged across the public entry points."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, InMemoryResultStore, Pipeline
from pynbodyext.properties import ParamContain, StellarPhotometry


def _sample(radius, masses):
    s = pynbody.new(star=len(radius))
    s["pos"] = SimArray(np.c_[radius, np.zeros((len(radius), 2))], "kpc")
    s["mass"] = SimArray(np.asarray(masses, dtype=float), "Msol")
    s["light"] = SimArray(np.ones(len(radius)), "W")
    return s


@pytest.mark.parametrize("weights", [[100.0, 1.0, 10.0], [1.0, 100.0, 10.0], [10.0, 0.0, 9.0]])
def test_discrete_radius_is_invariant_under_reordering_tied_particles(weights):
    s = _sample([1.0, 1.0, 10.0], weights)
    p = ParamContain(method="inverted_cdf")
    curve = Bin1D("r", 0, "11 kpc", 1)["r.icdf50@mass"]
    photo = StellarPhotometry(("light",), [0.0, 11.0], projected=False)
    out = Pipeline({"scalar": p, "bin": curve, "photo": photo})(s)
    # Convert the complete field before taking a scalar, as for any SimArray.
    for value in (out["scalar"], out["bin"], out["photo"]["half_mass_radius"]):
        np.testing.assert_allclose(value.in_units("pc"), 1000.0)


def test_interpolated_and_discrete_definitions_have_distinct_current_recipes():
    s = _sample([1.0, 2.0, 10.0], [100.0, 1.0, 1.0])
    legacy = ParamContain()
    assert legacy.to_signature().payload["version"] == 1
    assert CalculatorBase.from_key(legacy.signature_key).signature_key == legacy.signature_key
    assert legacy.signature_key == ParamContain(method="legacy").signature_key
    new = ParamContain(method="inverted_cdf")
    assert legacy.signature_key != new.signature_key
    store = InMemoryResultStore()
    assert legacy.run(s, store=store).value == 2.0
    assert new.run(s, store=store).value == 1.0
    assert CalculatorBase.from_key(new.signature_key).run(s, store=store).from_store


def test_inversion_preserves_fraction_order_and_handles_sparse_support():
    calc = ParamContain([0.75, 0.25, 0.5, 0.25], method="inverted_cdf")
    np.testing.assert_allclose(calc(_sample([1.0, 2.0, 10.0], [0.0, 1.0, 1.0])), [10.0, 2.0, 2.0, 2.0])
    np.testing.assert_allclose(calc(_sample([4.0], [2.0])), [4.0] * 4)
    assert np.isnan(calc(_sample([4.0], [0.0]))).all()
    with pytest.raises(ValueError, match="nonnegative"):
        calc(_sample([4.0, 5.0], [-1.0, 2.0]))
    with pytest.raises(ValueError, match="method"):
        ParamContain(method="median")


@pytest.mark.parametrize("percent", [3, 7, 14, 28, 35, 41, 47, 55, 56])
def test_fraction_at_and_either_side_of_an_exact_mass_jump(percent):
    s = _sample([1.0, 10.0], [percent, 100 - percent])
    f = percent / 100
    levels = [np.nextafter(f, 0), f, np.nextafter(f, 1)]
    radii = ParamContain(levels, method="inverted_cdf")(s)
    binned = Bin1D("r", 0, 11, 1)[f"r.icdf{percent}@mass"](s)
    np.testing.assert_array_equal(radii, [1.0, 1.0, 10.0])
    np.testing.assert_array_equal(binned, radii[1:2])
