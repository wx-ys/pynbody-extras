"""Check the standalone scaling and birth example against its physical identities."""

import runpy
from pathlib import Path

import numpy as np


def test_stellar_populations_scaling_example():
    demo = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "phase_space.py"))
    old, newborn = demo["measure"]()
    assert old.used.sum(axis=1).tolist() == [1024, 1024]
    assert old.current_mass[1] < old.current_mass[0]
    assert old.excess_mass[0, 0] == old.excess_mass[1, 0]
    np.testing.assert_allclose(old.excess_mass[0, 4:], old.excess_mass[1, 1:-3], rtol=2e-11)
    assert newborn.reasons == ("empty", None)
    assert np.isnan(newborn.excess_mass[0]).all()
    assert newborn.excess_mass[1, 0] > 0
