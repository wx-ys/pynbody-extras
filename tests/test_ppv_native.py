"""Compare native spectral integration with the original reflected SciPy CDF."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from scipy.special import ndtr

from pynbodyext.calculate import Bin1D
from pynbodyext.kernels import spectra as _spectra
from pynbodyext.extensions.properties import ppv


@pytest.fixture
def kernel():
    require_native()
    from pynbodyext import _native

    return _native.ppv_broaden_columns


def test_full_projection_borrows_velocity_and_skips_outside_pixel(monkeypatch, kernel):
    sim = pynbody.new(gas=4)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["pos"][:] = [[0, 0, 0], [0.5, 1, 0], [1, 1, 0], [2, 2, 0]]
    sim["vel"][:, 2] = [-20, 0, 1, 0]
    sim["mass"][:] = [2, 3, 4, 1e20]
    original = sim["vel"].copy()
    calls = []

    def check(edges, velocity, sigma, weights, pixels, *args):
        assert np.shares_memory(velocity, np.asarray(sim["vel"]))
        assert np.shares_memory(weights, np.asarray(sim["mass"]))
        assert not weights.flags.writeable
        assert sigma.strides == (0,)
        np.testing.assert_array_equal(pixels, [0, 1, 1, -1])
        calls.append(kernel(edges, velocity, sigma, weights, pixels, *args))
        return calls[-1]

    bins = Bin1D("x", edges=[0, 1]) @ Bin1D("y", edges=[0, 0.5, 1])
    calc = ppv.PPVCube(bins, [-15, 0, 3, 20], instrumental_sigma=2.5)
    monkeypatch.setattr(_spectra, "_native_broadener", lambda: check)
    actual = calc(sim)["cube"]
    assert len(calls) == 1 and np.shares_memory(actual, calls[0])
    monkeypatch.setattr(_spectra, "_native_broadener", lambda: None)
    reference = calc(sim)["cube"]
    np.testing.assert_array_equal(actual, reference)
    assert actual.units == reference.units
    np.testing.assert_array_equal(sim["vel"], original)


def test_mixed_widths_sharp_first_and_closed_final_edge(kernel):
    edges = np.array([-1.0, 0.0, 1.0])
    sharp = np.column_stack([np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf)]).ravel()
    # Two unit contributions would round away if deposited *after* the broad line.
    velocity = np.r_[0.5, 0.5, 1.0, sharp]
    sigma = np.zeros_like(velocity)
    sigma[0] = 1e-30
    weights = np.r_[2.0**53, 1, 1, 2.0 ** np.arange(len(sharp))]
    pixels = np.zeros(len(velocity), dtype=np.intp)
    pixels[3:] = 1
    actual = kernel(edges, velocity, sigma, weights, pixels, 3, ndtr)
    np.testing.assert_array_equal(actual, [[0, 2.0**53 + 2], [2 + 4 + 8, 16 + 32 + 64 + 128], [0, 0]])


def test_reflected_tails_and_adjacent_floating_point_edges(kernel):
    # Subtracting from 1 loses both the tiny upper tail and some near-zero bits.
    x = np.array([1e-15, 1e-10, 0.16, 1.0, 9.0, 12.0, 37.0, 38.0])
    positive = np.sort(np.r_[x, np.nextafter(x, np.inf)])
    edges = np.r_[-positive[::-1], -1e-16, 1e-17, positive]
    lo, hi = edges[:-1], edges[1:]
    expected = np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
    actual = kernel(edges, np.zeros(1), np.ones(1), np.ones(1), np.zeros(1, dtype=np.intp), 1, ndtr)
    np.testing.assert_array_equal(actual[0], expected)
    assert actual[0, 1] == actual[0, -2] > 0


def test_strided_read_only_inputs_and_bounded_cdf_workspace(kernel):
    rng = np.random.default_rng(719)
    n = 6117
    edges = np.linspace(-60, 50, 263)[::2]
    velocity = rng.normal(size=(n, 3))[::-1, 1]
    widths = np.geomspace(1e-200, 1e200, n)[::-1]
    widths[::19] = 0
    weights = 10 ** rng.uniform(-140, 140, n)
    pixels = rng.integers(-1, 13, n, dtype=np.intp)[::-1]
    arrays = (edges, velocity, widths, weights, pixels)
    for array in arrays:
        array.flags.writeable = False
    sizes = []

    def check(offsets, out):
        assert np.shares_memory(out, offsets)
        sizes.append(offsets.size)
        return ndtr(offsets, out=out)

    actual = kernel(*arrays, 14, check)
    assert len(sizes) > 1 and max(sizes) <= 262144
    assert sum(sizes) <= np.count_nonzero((pixels >= 0) & (widths > 0)) * (len(edges) + 1)
    assert actual.flags.owndata
    expected = _spectra._spectral_sum_python(*arrays, 14)
    np.testing.assert_array_equal(actual, expected)


def test_kernel_checks_input_buffers_and_overflow(kernel):
    edge, zero, one, pixel = np.arange(2.0), np.zeros(1), np.ones(1), np.zeros(1, dtype=np.intp)
    for args in (
        (edge[::-1], zero, one, one, pixel, 1),
        (edge, zero[None, :], one, one, pixel, 1),
        (edge, zero, one[:0], one, pixel, 1),
        (edge, zero, -one, one, pixel, 1),
        (edge, zero, one, one, pixel + 1, 1),
        (edge, zero, one, one, pixel - 2, 1),
        (edge, zero, one, one, pixel, -1),
        (edge, zero, one, one, pixel, np.iinfo(np.intp).max),
    ):
        with pytest.raises(ValueError):
            kernel(*args, ndtr)
    np.testing.assert_array_equal(
        kernel(edge, zero.astype(np.float32), one, one, pixel, 1, ndtr), kernel(edge, zero, one, one, pixel, 1, ndtr)
    )
    with pytest.raises((TypeError, ValueError)):
        kernel(edge, zero.astype(np.int32), one, one, pixel, 1, ndtr)
    huge = np.full(3, np.finfo(float).max)
    with pytest.raises(ValueError, match="Channel sums"):
        kernel(np.array([-10.0, 10.0]), np.zeros(3), np.ones(3), huge, np.zeros(3, dtype=np.intp), 1, ndtr)


def test_python_fallback_without_native_broadener(monkeypatch):
    import pynbodyext

    monkeypatch.setattr(pynbodyext, "_native", object(), raising=False)
    edges = np.array([-2.0, 2.0])
    args = edges, np.zeros(3), np.array([0.0, 1.0, 1.0]), np.ones(3), np.array([0, 0, -1]), 1
    np.testing.assert_array_equal(_spectra._spectral_sum(*args), [[1 + (ndtr(2.0) - ndtr(-2.0))]])
