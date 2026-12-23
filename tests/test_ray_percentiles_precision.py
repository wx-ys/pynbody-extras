"""Numerical boundaries of the inverse path CDF, including exact jumps."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.imaging.volume._distribution import _cdf_inverse


@pytest.fixture(params=["reference", "native"])
def inverse(request):
    def compute(x, y, a, b, levels):
        args = tuple(np.asarray(z, dtype=float) for z in (x, y, a, b))
        q = np.asarray(levels, dtype=float)
        if request.param == "reference":
            return _cdf_inverse(*args, q)
        require_native()
        from pynbodyext import _native

        offsets = np.array([0, len(x)], dtype=np.intp)
        return _native.ray_percentiles(*args, offsets, q)[:, 0]

    return compute


def test_exact_percentile_boundary_uses_the_lower_atom(inverse):
    values, weights = [1, 3], [7, 93]
    q = [7, np.nextafter(7.0, np.inf)]
    np.testing.assert_array_equal(inverse(values, values, weights, weights, q), [1, 3])


@pytest.mark.parametrize("continuous", [False, True])
def test_subdivision_preserves_the_first_value_at_half_mass(inverse, continuous):
    # Split just the upper atom. The lower half is an atom or a uniform ramp.
    x, y = [0 if continuous else 1] + [3] * 10, [1] + [3] * 10
    weights = [1] + [0.1] * 10
    np.testing.assert_allclose(inverse(x, y, weights, weights, [50]), [1], rtol=1e-14)


def test_inverse_linear_density_with_tiny_local_mass(inverse):
    # The ramp carries 1e-200 units of doubled mass against a distant atom
    # carrying 2. The requested level falls halfway through the ramp's mass.
    actual = inverse([0, 2], [1, 2], [0, 1], [1e-200, 1], [2.5e-199])
    np.testing.assert_allclose(actual, [np.sqrt(0.5)], rtol=1e-14)


@pytest.mark.parametrize("lo", [1e16 + 8, -1e16 - 10])
def test_neighboring_float_endpoints_bound_monotone_percentiles(inverse, lo):
    hi = np.nextafter(lo, np.inf)
    actual = inverse([lo], [hi], [1], [1], np.arange(101))
    assert actual[0] == lo and actual[-1] == hi
    assert np.all(np.diff(actual) >= 0)
