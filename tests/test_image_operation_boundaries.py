"""Data orientation, operation history and numerical edge cases of scalar maps."""

import numpy as np
import pynbody
import pytest
from scipy import ndimage, signal

from pynbodyext.calculate import Bin1D
from pynbodyext.imaging.image import ImageData, adaptive_bin_map, convolve_psf, gaussian_psf
from pynbodyext.imaging.image.noise import add_noise, add_poisson_noise
from pynbodyext.imaging.image.ops import OPERATIONS, ImageOps
from pynbodyext.imaging.image.smooth import downsample, median_filter, normalize


@pytest.fixture
def square_field():
    n = 20
    x, y = np.indices((n, n)).reshape(2, -1)
    sim = pynbody.new(dm=n * n)
    sim["x"] = x + 0.5
    sim["y"] = y + 0.5
    sim["mass"] = x + 1.0
    return (Bin1D("x", 0, n, n) @ Bin1D("y", 0, n, n))(sim)["mass.sum"]


def test_noise_uses_image_orientation_for_typed_fields(square_field):
    pixels = np.asarray(square_field.grid).T
    np.testing.assert_array_equal(add_noise(square_field, sigma=0), pixels)
    for kw in ("sigma", "snr"):
        actual = add_noise(np.ones_like(pixels), rng=1, **{kw: square_field})
        expected = add_noise(np.ones_like(pixels), rng=1, **{kw: pixels})
        np.testing.assert_array_equal(actual, expected)


def test_negative_poisson_rates_are_rejected_on_selected_pixels_only():
    with pytest.raises(ValueError, match="negative"):
        add_poisson_noise([[-1.0]], mask=[[True]])
    np.testing.assert_array_equal(add_poisson_noise([[-1.0, 0.0]], mask=[[False, True]]), [[-1, 0]])


def test_adaptive_free_function_orients_typed_mask(square_field):
    pytest.importorskip("powerbin")
    mask = square_field > 10
    result = adaptive_bin_map(square_field, square_field, mask=mask, target_nbins=4)
    np.testing.assert_array_equal(result.mask, np.asarray(mask.grid).T)


def test_compose_maps_orients_typed_mask(square_field):
    from pynbodyext.plot.image.compose import compose_maps

    mask = square_field / 20
    a = np.arange(400.0).reshape(20, 20)
    expected = compose_maps(a, -a, mask=np.asarray(mask.grid).T)
    np.testing.assert_array_equal(compose_maps(a, -a, mask=mask), expected)


def test_adaptive_map_retains_cosmological_context():
    pytest.importorskip("powerbin")
    source = ImageData(
        np.ones((20, 20)), extent=(0, 20, 0, 20), x_units="a kpc", y_units="a kpc", conversion_context={"a": 0.5}
    )
    painted = source.process.adaptive.bin(source, target_nbins=4).image
    assert painted.conversion_context == {"a": 0.5}
    np.testing.assert_allclose(painted.smooth(sigma="1 kpc").data, 1)


@pytest.mark.parametrize("extent", [(1, 1, 0, 1), (0, 1, 0, np.inf)])
def test_uniform_extent_must_define_finite_nonzero_spacing(extent):
    with pytest.raises(ValueError, match="increase|finite"):
        ImageData([[1]], extent=extent)


def test_reversed_extent_keeps_positive_pixel_width_and_orientation():
    image = ImageData([[1]], extent=(1, 0, 0, 1))
    assert image.pixel_size == (1, 1)
    assert image.with_data([[2]]).extent == image.extent


def test_asinh_history_includes_its_effective_parameter():
    result = ImageData([[1.0, 2.0, 5.0]]).display.normalize(stretch="asinh", asinh_a=10)
    assert result.ops[-1].params["asinh_a"] == 10


@pytest.mark.parametrize("family", ["display", "process"])
def test_registered_replacement_is_the_actual_view(monkeypatch, family):
    class View(ImageOps):
        pass

    monkeypatch.setitem(OPERATIONS, family, OPERATIONS[family])
    ImageData.register_ops(family, View, overwrite=True)
    assert isinstance(getattr(ImageData([[1]]), family), View)


@pytest.mark.parametrize("mode", ["reflect", "mirror"])
def test_median_padding_is_local(mode):
    a = np.arange(25.0).reshape(5, 5)
    corner = ndimage.median_filter(a, 3, mode=mode)[0, 0]
    assert median_filter(a, mode=mode)[0, 0] == corner
    a[-1, -1] = np.nan
    assert median_filter(a, mode=mode)[0, 0] == corner


def test_masked_even_median_window_uses_the_scipy_origin():
    a = np.arange(25.0).reshape(5, 5)
    result = median_filter(a, size=2, mask=a > 0)
    assert result.shape == a.shape and np.isnan(result[0, 0])
    assert result[2, 2] == np.median(a[1:3, 1:3])


def test_median_average_does_not_overflow():
    a = np.full((5, 5), 1.7e308)
    a[1, 2] = np.nan
    assert median_filter(a)[2, 2] == 1.7e308


def test_downsampling_excludes_both_infinities():
    np.testing.assert_array_equal(downsample([[1, 2], [np.inf, -np.inf]]), [[1.5]])


def test_histogram_stretch_ignores_invalid_samples_and_preserves_ties():
    values = [0, 0, 0, 1]
    result = normalize([*values, np.nan, np.inf], stretch="hist")
    np.testing.assert_array_equal(result[:4], normalize(values, stretch="hist"))
    assert result[0] == result[1] == result[2] < result[3]
    assert np.isnan(result[4:]).all()


@pytest.mark.parametrize("a", [0, -1, np.inf])
def test_asinh_requires_positive_finite_softening(a):
    with pytest.raises(ValueError, match="asinh_a"):
        normalize([0, 1], stretch="asinh", asinh_a=a)


@pytest.mark.parametrize("mode", ["full", "valid"])
@pytest.mark.parametrize("method", ["direct", "fft"])
def test_convolution_output_support_tracks_scipy_shape(mode, method):
    data = np.arange(25.0).reshape(5, 5)
    for size in (3, 5):
        kernel = np.ones((size, size))
        result = convolve_psf(data, kernel, mode=mode, method=method)
        expected = signal.convolve(data, kernel, mode) / signal.convolve(np.ones_like(data), kernel, mode)
        assert result.shape == expected.shape
        np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("mode", ["full", "valid"])
def test_image_psf_only_accepts_size_preserving_modes(mode):
    source = ImageData(np.eye(5))
    with pytest.raises(ValueError, match="geometry"):
        source.process.psf.convolve(np.ones((3, 3)), mode=mode)


def test_unnormalized_psf_preserves_gain():
    np.testing.assert_array_equal(convolve_psf([[1.0]], [[2.0]], normalize=False), [[2.0]])
    image = np.eye(7)
    kernel = gaussian_psf(sigma=1, shape=image.shape, normalize=False)
    np.testing.assert_allclose(convolve_psf(image, sigma=1, normalize=False), signal.convolve(image, kernel, "same"))


def test_explicit_direct_method_avoids_fft(monkeypatch):
    monkeypatch.setattr(signal, "fftconvolve", lambda *a, **kw: pytest.fail("unexpected FFT"))
    calls = []
    actual = signal.convolve

    def record(*args, **kwargs):
        calls.append(kwargs.get("method"))
        return actual(*args, **kwargs)

    monkeypatch.setattr(signal, "convolve", record)
    convolve_psf(np.ones((50, 50)), np.ones((11, 11)), method="direct")
    assert calls and set(calls) == {"direct"}


def test_explicit_psf_size_respects_centre_and_shape():
    assert gaussian_psf(sigma=1, size=7, shape=(3, 4)).shape == (3, 3)


@pytest.mark.parametrize("options", [{"e": 0.5}, {"pixel_scale": 1.0}])
def test_image_psf_supports_scalar_width_and_explicit_pixel_scale(options):
    image = ImageData(np.eye(5))
    blurred = image.process.psf.convolve(sigma=1, **options)
    np.testing.assert_allclose(blurred.data, convolve_psf(image.data, sigma=1, **options))
