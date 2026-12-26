"""Self exclusion, scalar lengths and call-local thread settings."""

import sys
from ctypes import CDLL

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

require_native()

from pynbodyext.gravity import Gravity, KernelKind, calculate_acceleration, calculate_potential


@pytest.mark.parametrize("order", [0, 2, 3, 4, 5])
@pytest.mark.parametrize("target_mass", [0.5, 1.0])
def test_self_gravity_opens_the_target_branch(order, target_mass):
    # The root's centre of mass is far enough to pass the opening criterion.
    g = Gravity(np.array([[0.0] * 3, [1.0] * 3]), np.array([target_mass, 6.0]), leaf_capacity=1, multipole_order=order)
    np.testing.assert_allclose(g.tree_potentials(theta=0.7)[0], -6 / np.sqrt(3))
    np.testing.assert_allclose(g.tree_accelerations(theta=0.7)[0], np.full(3, 6 / (3 * np.sqrt(3))))


@pytest.mark.parametrize("calculate", [calculate_acceleration, calculate_potential])
def test_snapshot_numpy_scalar_softening(calculate):
    sim = pynbody.new(dm=1)
    sim["pos"] = SimArray(np.zeros((1, 3)), "kpc")
    sim["mass"] = SimArray([1.0], "Msol")
    points = np.array([[1.0, 0, 0]])
    options = {"kernel": KernelKind.Plummer, "method": "direct"}
    expected = calculate(sim, points, softening=0.5, **options)
    np.testing.assert_array_equal(calculate(sim, points, softening=np.float32(0.5), **options), expected)


def test_gravity_thread_override_is_call_local():
    from pynbodyext import _native

    try:
        runtime = CDLL("vcomp140.dll" if sys.platform == "win32" else _native.__file__)
        before = runtime.omp_get_max_threads()
    except (OSError, AttributeError):
        pytest.skip("OpenMP runtime unavailable")
    try:
        g = Gravity(np.ones((1, 3)), np.ones(1))
        g.direct_potentials(threads=2 if before == 1 else 1)
        assert runtime.omp_get_max_threads() == before
    finally:
        runtime.omp_set_num_threads(before)
