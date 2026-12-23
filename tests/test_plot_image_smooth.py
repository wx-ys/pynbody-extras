"""Tests for ``pynbodyext.imaging.image.smooth``.

Covers NaN-aware smoothing, unit-aware kernel sizes, display stretches, and
block downsampling.
"""

from __future__ import annotations

import numpy as np
import pytest

from pynbodyext.imaging.image.smooth import box_smooth, downsample, gaussian_smooth, median_filter, normalize


def impulse(shape: tuple[int, int] = (15, 15), value: float = 1.0) -> np.ndarray:
    data = np.zeros(shape, dtype=float)
    data[shape[0] // 2, shape[1] // 2] = value
    return data


# ---------------------------------------------------------------------------
# gaussian_smooth
# ---------------------------------------------------------------------------


def test_gaussian_smooth_conserves_total_signal() -> None:
    smoothed = gaussian_smooth(impulse(), sigma=1.0)
    assert smoothed.sum() == pytest.approx(1.0, rel=1e-6)


def test_gaussian_smooth_spreads_signal_over_neighbours() -> None:
    smoothed = gaussian_smooth(impulse(), sigma=1.0)
    assert smoothed[7, 7] > smoothed[7, 8] > smoothed[7, 9] > 0


def test_gaussian_smooth_fwhm_and_sigma_agree() -> None:
    fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0))  # fwhm of a sigma=1 kernel
    np.testing.assert_allclose(gaussian_smooth(impulse(), fwhm=fwhm), gaussian_smooth(impulse(), sigma=1.0))


def test_gaussian_smooth_requires_exactly_one_width() -> None:
    with pytest.raises(ValueError, match="sigma.*fwhm|fwhm.*sigma"):
        gaussian_smooth(impulse())
    with pytest.raises(ValueError, match="sigma.*fwhm|fwhm.*sigma"):
        gaussian_smooth(impulse(), sigma=1.0, fwhm=1.0)


def test_gaussian_smooth_is_nan_aware() -> None:
    data = np.ones((9, 9))
    data[4, 4] = np.nan

    smoothed = gaussian_smooth(data, sigma=1.5)

    assert np.isnan(smoothed[4, 4])
    np.testing.assert_allclose(smoothed[~np.isnan(smoothed)], 1.0, rtol=1e-9)


def test_gaussian_smooth_leaves_non_finite_input_non_finite() -> None:
    clean = impulse()
    data = clean.copy()
    data[0, 0] = np.inf

    smoothed = gaussian_smooth(data, sigma=1.0)

    assert not np.isfinite(smoothed[0, 0])
    # A bad corner must not leak into the rest of the image.
    np.testing.assert_allclose(smoothed[7, 7], gaussian_smooth(clean, sigma=1.0)[7, 7])


def test_gaussian_smooth_honours_mask() -> None:
    data = np.ones((11, 11))

    smoothed = gaussian_smooth(data, sigma=1.0, mask=np.zeros((11, 11), dtype=bool))

    assert np.isnan(smoothed).all()


def test_gaussian_smooth_uses_pixel_scale_for_kernel_width() -> None:
    data = impulse()
    np.testing.assert_allclose(
        gaussian_smooth(data, fwhm=0.5, pixel_scale=(0.25, 0.25)), gaussian_smooth(data, fwhm=2.0)
    )


def test_gaussian_smooth_accepts_per_axis_width() -> None:
    anisotropic = gaussian_smooth(impulse(), sigma=(0.0, 2.0))
    isotropic = gaussian_smooth(impulse(), sigma=2.0)

    assert np.isclose(anisotropic.sum(), 1.0)
    assert not np.allclose(anisotropic, isotropic)


def test_gaussian_smooth_rejects_non_2d_input() -> None:
    with pytest.raises(ValueError, match="2-D"):
        gaussian_smooth(np.zeros(5), sigma=1.0)


# ---------------------------------------------------------------------------
# box_smooth / median_filter
# ---------------------------------------------------------------------------


def test_box_smooth_averages_neighbours() -> None:
    data = np.zeros((5, 5))
    data[2, 2] = 9.0

    smoothed = box_smooth(data, size=3)

    np.testing.assert_allclose(smoothed[2, 2], 1.0)


def test_box_smooth_is_nan_aware() -> None:
    data = np.ones((7, 7))
    data[3, 3] = np.nan

    smoothed = box_smooth(data, size=3)

    assert np.isnan(smoothed[3, 3])
    np.testing.assert_allclose(smoothed[0, 0], 1.0)


def test_median_filter_removes_hot_pixel() -> None:
    data = np.zeros((5, 5))
    data[2, 2] = 100.0

    filtered = median_filter(data, size=3)

    np.testing.assert_allclose(filtered, 0.0)


def _nearest_valid_median(data, size, mask):
    """Small reference: enumerate neighbours and clamp their coordinates."""
    ky, kx = (size, size) if isinstance(size, int) else size
    valid = np.isfinite(data) & mask
    expected = np.full(data.shape, np.nan)
    for y, x in np.ndindex(data.shape):
        if not valid[y, x]:
            continue
        neighbours = []
        for dy in range(-(ky // 2), ky // 2 + 1):
            for dx in range(-(kx // 2), kx // 2 + 1):
                yy = min(max(y + dy, 0), data.shape[0] - 1)
                xx = min(max(x + dx, 0), data.shape[1] - 1)
                if valid[yy, xx]:
                    neighbours.append(data[yy, xx])
        expected[y, x] = np.median(neighbours)
    return expected


@pytest.mark.parametrize("size", [(3, 5), (5, 3), 3])
@pytest.mark.parametrize("invalid", ["mask", "nonfinite"])
def test_median_filter_matches_neighbours_for_each_axis(size, invalid):
    data = np.random.default_rng(7).normal(size=(6, 7))
    mask = np.ones(data.shape, dtype=bool)
    if invalid == "mask":
        mask[0, 0] = mask[2, 3] = mask[-1, -1] = False
    else:
        data[0, 0] = data[2, 3] = np.nan
        data[-1, -1] = np.inf
    original = data.copy()
    expected = _nearest_valid_median(data, size, mask)

    actual = median_filter(data, size=size, mask=mask if invalid == "mask" else None)

    assert actual.shape == data.shape
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize("size", [(3, 5), (5, 3)])
def test_median_filter_all_masked_keeps_rectangular_image_shape(size):
    data = np.ones((6, 7))
    actual = median_filter(data, size=size, mask=np.zeros(data.shape, dtype=bool))
    assert actual.shape == data.shape
    assert np.isnan(actual).all()


@pytest.mark.parametrize("size", [(3, 5), (5, 3)])
def test_image_median_keeps_geometry_and_records_rectangular_window(size):
    from pynbodyext.plot.image import ImageData

    data = np.random.default_rng(9).normal(size=(6, 7))
    mask = np.ones(data.shape, dtype=bool)
    mask[1, 2] = False
    source = ImageData(data, extent=(0, 14, 0, 6), units="Msol", x_units="kpc", y_units="kpc")

    filtered = source.process.smooth.median(size=size, mask=mask)

    np.testing.assert_allclose(filtered.data, _nearest_valid_median(data, size, mask), equal_nan=True)
    assert filtered.shape == source.shape
    assert filtered.extent == source.extent
    np.testing.assert_array_equal(filtered.x_edges, source.x_edges)
    np.testing.assert_array_equal(filtered.y_edges, source.y_edges)
    assert filtered.units == source.units
    assert filtered.x_units == filtered.y_units == "kpc"
    assert filtered.ops[-1].name == "median_filter"
    assert filtered.ops[-1].params["size"] == size
    assert source.ops == ()


def _constant_valid_median(data, size, mask):
    """Reference: crop each neighbourhood to real pixels, excluding invalid samples."""
    ky, kx = size
    valid = np.isfinite(data) & mask
    expected = np.full(data.shape, np.nan)
    for y, x in np.ndindex(data.shape):
        if not valid[y, x]:
            continue
        rows = slice(max(0, y - ky // 2), min(data.shape[0], y + (ky + 1) // 2))
        cols = slice(max(0, x - kx // 2), min(data.shape[1], x + (kx + 1) // 2))
        expected[y, x] = np.median(data[rows, cols][valid[rows, cols]])
    return expected


@pytest.mark.parametrize("size", [(3, 3), (3, 5), (5, 3), (2, 4), (4, 2)])
@pytest.mark.parametrize("invalid", ["none", "mask", "nonfinite"])
@pytest.mark.parametrize("sign", [1, -1])
def test_constant_median_uses_only_real_valid_neighbours(size, invalid, sign):
    data = sign * np.random.default_rng(13).uniform(10, 100, (6, 7))
    mask = np.ones(data.shape, dtype=bool)
    if invalid == "mask":
        mask[0, 0] = mask[2, 3] = mask[-1, -1] = False
    elif invalid == "nonfinite":
        data[0, 0], data[2, 3], data[-1, -1] = np.nan, np.inf, -np.inf
    original = data.copy()
    expected = _constant_valid_median(data, size, mask)

    actual = median_filter(data, size=size, mode="constant", mask=mask)

    np.testing.assert_allclose(actual, expected, equal_nan=True)
    np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize("shape", [(1, 1), (1, 4), (4, 1)])
def test_constant_median_handles_singleton_axes(shape):
    data = 10.0 + np.arange(np.prod(shape)).reshape(shape)
    expected = _constant_valid_median(data, (3, 5), np.ones(shape, dtype=bool))
    np.testing.assert_allclose(median_filter(data, size=(3, 5), mode="constant"), expected)


@pytest.mark.parametrize("invalid", ["mask", "nonfinite"])
def test_constant_median_preserves_all_invalid_centres(invalid):
    data = np.full((2, 3), np.nan if invalid == "nonfinite" else 20.0)
    mask = np.zeros(data.shape, dtype=bool) if invalid == "mask" else None
    actual = median_filter(data, size=(3, 5), mode="constant", mask=mask)
    assert actual.shape == data.shape
    assert np.isnan(actual).all()


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0)])
@pytest.mark.parametrize("size", [3, (2, 4)])
def test_constant_median_preserves_empty_image_shape(shape, size):
    data = np.empty(shape)
    actual = median_filter(data, size=size, mode="constant")
    assert actual.shape == data.shape
    assert actual.size == 0
    assert actual is not data


def test_image_constant_median_preserves_metadata_and_records_mode():
    from pynbodyext.plot.image import ImageData

    data = np.array([[10., 20.], [30., np.nan]])
    source = ImageData(data, extent=(0, 4, 0, 6), units="Msol", x_units="kpc", y_units="kpc")
    filtered = source.process.smooth.median(size=(3, 5), mode="constant")

    np.testing.assert_allclose(filtered.data, [[20., 20.], [20., np.nan]], equal_nan=True)
    assert filtered.extent == source.extent
    np.testing.assert_array_equal(filtered.x_edges, source.x_edges)
    np.testing.assert_array_equal(filtered.y_edges, source.y_edges)
    assert filtered.units == source.units
    assert filtered.x_units == filtered.y_units == "kpc"
    assert filtered.ops[-1].name == "median_filter"
    assert filtered.ops[-1].params["mode"] == "constant"
    assert filtered.ops[-1].params["size"] == (3, 5)
    assert source.ops == ()


@pytest.mark.parametrize("value", [1e308, -1e308, np.nextafter(0., 1.)])
@pytest.mark.parametrize("masked", [False, True])
def test_constant_median_keeps_representable_extreme_values(value, masked):
    data = np.full((3, 3), value)
    mask = np.ones(data.shape, dtype=bool)
    if masked:
        mask[-1, -1] = False
    actual = median_filter(data, size=3, mode="constant", mask=mask)
    np.testing.assert_array_equal(actual[mask], data[mask])
    if masked:
        assert np.isnan(actual[-1, -1])


@pytest.mark.parametrize("size", [(3, 5), (7, 9)])
def test_constant_median_bounds_temporary_window_batches(monkeypatch, size):
    import pynbodyext.imaging.image.smooth as smooth_module

    budget = 32
    monkeypatch.setattr(smooth_module, "_MEDIAN_BATCH_ELEMENTS", budget, raising=False)
    original_median = np.nanmedian
    calls = []

    def bounded_median(values, *args, **kwargs):
        calls.append(values.size)
        assert values.size <= max(budget, np.prod(size))
        return original_median(values, *args, **kwargs)

    monkeypatch.setattr(np, "nanmedian", bounded_median)
    data = 10. + np.arange(42).reshape(6, 7)
    expected = _constant_valid_median(data, size, np.ones(data.shape, dtype=bool))
    actual = median_filter(data, size=size, mode="constant")
    np.testing.assert_array_equal(actual, expected)
    assert len(calls) > 1


# ---------------------------------------------------------------------------
# normalize
# ---------------------------------------------------------------------------


def test_normalize_linear_maps_range_to_unit_interval() -> None:
    values = np.array([[0.0, 5.0], [10.0, 2.5]])

    normalized = normalize(values)

    assert normalized.min() == 0.0
    assert normalized.max() == 1.0
    assert normalized[1, 1] == pytest.approx(0.25)


def test_normalize_honours_explicit_limits() -> None:
    normalized = normalize(np.array([0.0, 5.0, 10.0]), vmin=0.0, vmax=20.0)
    np.testing.assert_allclose(normalized, [0.0, 0.25, 0.5])


def test_normalize_clips_to_unit_interval() -> None:
    normalized = normalize(np.array([-10.0, 0.0, 20.0]), vmin=0.0, vmax=10.0)
    np.testing.assert_allclose(normalized, [0.0, 0.0, 1.0])


def test_normalize_uses_percentiles_for_robust_limits() -> None:
    values = np.concatenate([np.linspace(0.0, 1.0, 100), [1000.0]])

    full = normalize(values, percentiles=(0, 100))
    robust = normalize(values, percentiles=(0, 99))

    assert full[-1] == pytest.approx(1.0)
    assert full[50] < 0.01  # the single outlier sets the whole scale
    assert robust[-1] == 1.0
    assert robust[50] == pytest.approx(0.5, abs=0.02)


def test_normalize_keeps_non_finite_values_non_finite() -> None:
    values = np.array([[0.0, np.nan], [np.inf, 1.0]])

    normalized = normalize(values)

    assert np.isnan(normalized[0, 1])
    assert np.isnan(normalized[1, 0])


def test_normalize_returns_zeros_when_limits_are_equal() -> None:
    np.testing.assert_allclose(normalize(np.full((2, 2), 3.0)), 0.0)


@pytest.mark.parametrize("stretch", ["sqrt", "log", "asinh", "hist"])
def test_stretches_are_monotonic_and_bounded(stretch: str) -> None:
    values = np.linspace(0.0, 100.0, 101)

    normalized = normalize(values, stretch=stretch)

    assert normalized.min() == pytest.approx(0.0)
    assert normalized.max() == pytest.approx(1.0)
    assert np.all(np.diff(normalized) >= 0)


def test_log_stretch_boosts_low_end() -> None:
    values = np.array([0.0, 10.0, 100.0])

    linear = normalize(values)
    log = normalize(values, stretch="log")

    assert log[1] > linear[1]


def test_normalize_rejects_unknown_stretch() -> None:
    with pytest.raises(ValueError, match="stretch"):
        normalize(np.zeros((2, 2)), stretch="gamma")


# ---------------------------------------------------------------------------
# downsample
# ---------------------------------------------------------------------------


def test_downsample_block_mean() -> None:
    data = np.arange(16.0).reshape(4, 4)

    reduced = downsample(data, factor=2)

    assert reduced.shape == (2, 2)
    np.testing.assert_allclose(reduced, [[2.5, 4.5], [10.5, 12.5]])


def test_downsample_block_sum_and_median() -> None:
    data = np.arange(16.0).reshape(4, 4)

    np.testing.assert_allclose(downsample(data, factor=2, func="sum"), [[10.0, 18.0], [42.0, 50.0]])
    np.testing.assert_allclose(downsample(data, factor=4, func="median"), [[7.5]])


def test_downsample_is_nan_aware() -> None:
    data = np.ones((4, 4))
    data[0, 0] = np.nan

    reduced = downsample(data, factor=2)

    np.testing.assert_allclose(reduced, 1.0)


def test_downsample_rejects_incomplete_blocks() -> None:
    with pytest.raises(ValueError, match="divisible"):
        downsample(np.zeros((5, 4)), factor=2)


def test_downsample_rejects_unknown_func() -> None:
    with pytest.raises(ValueError, match="func"):
        downsample(np.zeros((4, 4)), factor=2, func="mode")
