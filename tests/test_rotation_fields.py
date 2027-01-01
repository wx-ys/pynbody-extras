"""Check the field role independently of the time at which a column is read."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_arepo_snapshot import _material

from pynbodyext.calculate import CalculatorBase
from pynbodyext.properties import ParamSum
from pynbodyext.snapshots import load_arepo
from pynbodyext.transforms import AlignVec


@pytest.mark.parametrize("preload", [True, False])
def test_alignment_keeps_element_channels_on_native_lazy_load(tmp_path, preload):
    path = tmp_path / "snap_099.hdf5"
    _material(path)
    sim = load_arepo(path)
    # The four gas cells contain [1, 2, 3, 4] code masses at h=0.5.
    expected = 0.75 * sim.gas["mass"].in_units("Msol").sum()
    positions = np.asarray(sim["pos"]).copy()
    elements = np.tile([0.75, 0.24, 0.01], (4, 1))
    if preload:
        np.testing.assert_array_equal(sim.gas["GFM_Metals"], elements)
    else:
        assert "GFM_Metals" not in sim.gas.keys()
    with AlignVec([-1.0, 0.0, 0.0])(sim):
        np.testing.assert_array_equal(sim.gas["GFM_Metals"], elements)
        np.testing.assert_allclose(sim.gas["mH"].in_units("Msol").sum(), expected)
        np.testing.assert_allclose(sim["z"], -positions[:, 0])
        np.testing.assert_allclose(sim.star["vz"], -16)
    np.testing.assert_array_equal(sim["pos"], positions)
    np.testing.assert_array_equal(sim.gas["GFM_Metals"], elements)
    np.testing.assert_allclose(sim.star["vx"], 16)


def test_aligned_property_does_not_rotate_ids_or_element_fractions():
    sim = pynbody.new(gas=2)
    sim["tag"] = np.arange(6, dtype=np.uint64).reshape(2, 3) + 2**54
    tags = sim["tag"].copy()
    sim["tag"].flags.writeable = False
    sim["B"] = SimArray([[2.0, 0, 0], [3.0, 0, 0]], "G")
    field = sim["B"].copy()
    sim["vector"] = SimArray([[4.0, 0, 0], [5.0, 0, 0]], "km s^-1")
    original = sim["vector"].copy()
    calc = AlignVec([-1.0, 0, 0], extra_vectors=("vector",))
    assert calc.signature_key != AlignVec([-1.0, 0, 0]).signature_key
    for rotate in (calc, CalculatorBase.from_key(calc.signature_key)):
        with rotate(sim):
            np.testing.assert_array_equal(sim["tag"], tags)
            np.testing.assert_array_equal(sim["B"][:, 2], [-2, -3])
            np.testing.assert_array_equal(sim["vector"][:, 2], [-4, -5])
        np.testing.assert_array_equal(sim["vector"], original)
        np.testing.assert_array_equal(sim["B"], field)
        np.testing.assert_array_equal(sim["tag"], tags)
    with pytest.raises(ValueError, match="mask"):
        ParamSum("x").transform(AlignVec(np.ma.array([1, 0, 0], mask=[True, False, False])))(sim)
