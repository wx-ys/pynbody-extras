"""Ordinary bin percentiles must retain the scalar statistics' definitions."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins import _query_engines as engines
from pynbodyext.calculate.bins.statistics import Median, Percentile, register_pipeline_transform


@pytest.fixture
def kernel():
    require_native()
    from pynbodyext import _native

    return _native.bin_percentile


def test_builtin_percentiles_take_one_csr_call_and_keep_units_and_cache(kernel, monkeypatch):
    sim = pynbody.new(dm=5)
    sim["r"] = np.array([0.3, 2.4, 4.1, 0.5, 0.7])
    sim["vz"] = SimArray([-2.0, 9.0, -44.0, -1.0, 5.0], "km s^-1")
    sim["mass"] = SimArray([3, 4, 5, 8, 9], "Msol")
    grid = Bin1D("r", 0, 3, 3)(sim)
    calls = []

    def record(values, indptr, percentile, weights):
        assert indptr is grid.model.bin_indptr
        np.testing.assert_array_equal(values, [2, 1, 5, 9])
        if weights is not None:
            np.testing.assert_array_equal(weights, [3, 8, 9, 4])
        calls.append(percentile)
        return kernel(values, indptr, percentile, weights)

    monkeypatch.setattr(engines, "_native_percentile", lambda: record)
    result = grid.stat("vz", "p12.5", weight="mass", transforms=["abs"])
    assert result is grid.stat("vz", "p12.5", weight="mass", transforms=["abs"])
    assert result.units == sim["vz"].units
    np.testing.assert_array_equal(result, [1.5, np.nan, 9.0])
    np.testing.assert_array_equal(grid["vz.abs.med"], [2, np.nan, 9])
    assert calls == [12.5, 50.0]


@pytest.mark.parametrize("weighted", [False, True])
def test_csr_matches_independent_bins_with_extreme_weights_ties_and_strides(kernel, weighted):
    rng = np.random.default_rng(4)
    sizes = np.r_[2, 3, 3, 0, 1, 4, 3, rng.integers(0, 50, 65)]
    ptr = np.r_[0, sizes.cumsum()].astype(np.intp)
    values = rng.normal(size=(ptr[-1], 3))[::-1, 2]
    values[:16] = [0, 1, 2, 3, 4, 1, 2, 3, 5, 1, 1, 2, 3, np.nan, 3, 4]
    weights = rng.uniform(size=ptr[-1])[::-1]
    weights[:16] = [1e22, 1e22, 1, 1, 1, 1e22, 1, 1, 0, 10, 1, 2, 3, 1, -1, 0]
    weights[16:20] = [0, -1, np.nan, 1]
    values.flags.writeable = weights.flags.writeable = ptr.flags.writeable = False
    for q in (0.0, 0.1, 16.0, 50.0, 84.25, 100.0):
        stat = Percentile(f"p{q}", q)
        expected = [stat(values[a:b], weights[a:b] if weighted else None) for a, b in zip(ptr[:-1], ptr[1:])]
        actual = kernel(values, ptr, q, weights if weighted else None)
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15, equal_nan=True)


def test_custom_median_does_not_inherit_builtin_fast_path(extension_registry, monkeypatch):
    class FirstSample(Median):
        example_name = "first_sample_native_probe"

        def __call__(self, arr, weight):
            return float(arr[0])

    sim = pynbody.new(star=3)
    sim["r"] = np.array([0.1, 0.2, 0.3])
    sim["mass"] = SimArray([8.0, 3.0, 2.0], "Msol")
    grid = Bin1D("r", 0, 1, 1)(sim)
    monkeypatch.setattr(engines, "_native_percentile", lambda: pytest.fail("Unexpected native query"))
    np.testing.assert_array_equal(grid["mass.first_sample_native_probe"], [8])


def test_transformed_dtype_keeps_scalar_conversion(extension_registry, monkeypatch):
    register_pipeline_transform("native_single_probe", lambda a: a.astype(np.float32))
    sim = pynbody.new(dm=2)
    sim["r"] = np.array([0.1, 0.2])
    sim["mass"] = SimArray([1.0, 1.0 + 2**-25], "Msol")
    grid = Bin1D("r", 0, 1, 1)(sim)
    monkeypatch.setattr(engines, "_native_percentile", lambda: pytest.fail("Unexpected native query"))
    np.testing.assert_array_equal(grid["mass.native_single_probe.p50"], [1.0])


@pytest.mark.parametrize("weighted", [False, True])
def test_signed_zero_and_exact_cancellation_match_numpy(monkeypatch, weighted):
    sim = pynbody.new(dm=6)
    sim["r"] = np.repeat(np.arange(3, dtype=float) + 0.1, 2)
    sim["vz"] = SimArray([-0.0, 1.0, 0.0, -0.0, -1.0, 1.0], "km s^-1")
    sim["mass"] = SimArray(np.ones(6), "Msol")
    calc = Bin1D("r", 0, 3, 3)

    def percentiles():
        grid = calc(sim)
        return np.array([grid.stat("vz", q, weight="mass" if weighted else None) for q in ("p0", "p50", "p100")])

    expected = np.array([[0.0, 0.0, -1.0], [0.5, 0.0, 0.0], [1.0, 0.0, 1.0]])
    if weighted:
        # The shifted weighted curve returns the first and last sorted samples exactly.
        expected[0, 0] = expected[-1, 1] = -0.0
    if engines._native_percentile() is not None:
        actual = percentiles()
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
    monkeypatch.setattr(engines, "_native_percentile", lambda: None)
    fallback = percentiles()
    np.testing.assert_array_equal(fallback, expected)
    np.testing.assert_array_equal(np.signbit(fallback), np.signbit(expected))


@pytest.mark.parametrize("weighted", [False, True])
def test_optional_fallback_preserves_extreme_and_nonfinite_inputs(monkeypatch, weighted):
    sim = pynbody.new(dm=8)
    sim["r"] = np.repeat(np.arange(4, dtype=float) + 0.1, 2)
    sim["vz"] = SimArray([1.0, np.inf, np.nan, 2.0, -1e308, 1e308, 4.0, 6.0], "km s^-1")
    sim["mass"] = SimArray([2, 3, 1, 2, 3, 4, 1, np.inf], "Msol")
    calc = Bin1D("r", 0, 4, 4)
    with np.errstate(all="ignore"):
        expected = [1.0, 2.0, 0.0, 4.0 if weighted else 5.0]
        if engines._native_percentile() is not None:
            actual = calc(sim).stat("vz", "median", weight="mass" if weighted else None)
            np.testing.assert_array_equal(actual, expected)
        monkeypatch.setattr(engines, "_native_percentile", lambda: None)
        fallback = calc(sim).stat("vz", "median", weight="mass" if weighted else None)
        np.testing.assert_array_equal(fallback, expected)


def test_native_bounds_are_checked(kernel):
    values = np.array([1.0, 2.0])
    for offsets in ([], [1, 2], [0, 3], [0, -1, 2], [0, 3, 2], [0, 2, 1, 2]):
        with pytest.raises(ValueError):
            kernel(values, np.array(offsets, dtype=np.intp), 50)
    ptr = np.array([0, 2], dtype=np.intp)
    for q in (np.nan, np.inf, -1.0, 101.0):
        with pytest.raises(ValueError):
            kernel(values, ptr, q)
    with pytest.raises(ValueError):
        kernel(values, ptr, 50, np.ones(1))
    with pytest.raises(ValueError):
        kernel(values[:, None], ptr, 50)
    with pytest.raises(TypeError):
        kernel(values.astype(np.float32), ptr, 50)


def test_interpolation_preserves_separate_rounding_under_cancellation(kernel):
    values = np.array([-1e14, 9e14])
    offsets = np.array([0, 2], dtype=np.intp)
    for weights in (None, np.ones(2)):
        # Fusing the multiplication with the addition would leave ~0.00555.
        assert Percentile("p10", 10)(values, weights) == 0
        assert kernel(values, offsets, 10, weights)[0] == 0
