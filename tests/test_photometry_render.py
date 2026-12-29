"""Independent flux, sampling, PSF and detector checks for projected components."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erf, ndtr

from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import render


def grid(rows=49, columns=63, step=1.0):
    x, y = columns * step / 2, rows * step / 2
    return ImageData(np.zeros((rows, columns)), extent=(-x, x, -y, y))


@pytest.mark.parametrize("sampling", [2, 3])
@pytest.mark.parametrize("surface", [False, True])
def test_fine_psf_binning_includes_exterior_flux_and_preserves_detector_area(sampling, surface):
    from scipy.signal import convolve2d

    frame = ImageData(np.zeros((7, 9)), extent=(4.5, -4.5, -7000, 7000), x_units="kpc", y_units="pc")
    # Asymmetric response and a source just outside the measured footprint.
    k = np.array([[0, 0, 1, 0, 0], [0, 1, 4, 2, 0], [1, 0, 0, 0, 0]], dtype=float)
    model = {"spot": {"profile": "gaussian", "x0": 4.61, "y0": 1.18, "sigma": 0.45, "q": 0.6, "pa": 29, "flux": 33}}
    result = render(frame, model, psf=k, psf_oversample=sampling, surface_brightness=surface, background=3.0)

    # Make an independent fine image with two extra detector pixels on each edge.
    high = ImageData(np.zeros((11 * sampling, 13 * sampling)), extent=(6.5, -6.5, -11, 11))
    blurred = convolve2d(render(high, model).data, k / k.sum(), mode="same")
    pad = 2 * sampling
    core = blurred[pad:-pad, pad:-pad]
    expected = core.reshape(7, sampling, 9, sampling).sum(axis=(1, 3))
    assert 0 < expected.sum() < 33
    np.testing.assert_allclose(result.data, expected / (2 if surface else 1) + 3, atol=1e-12)


@pytest.mark.parametrize("x0,y0", [(0.13, 0.18), (-5.81, 3.73), (6.17, -5.27), (0.0, -1.0), (41.0, 0.5)])
def test_sparse_response_against_full_convolution_at_detector_edges(x0, y0):
    from scipy.signal import convolve2d

    kernel = np.arange(9 * 13, dtype=float).reshape(9, 13) ** 2
    kernel[::2, 1::3] = 0.0
    point = {"source": {"profile": "point", "x0": x0, "y0": y0}}
    # Pad by the exact kernel radii in fine-grid units.
    large = ImageData(np.zeros((30, 38)), extent=(-9.5, 9.5, -7.5, 7.5))
    pixels = render(large, point).data
    fine = convolve2d(pixels, kernel / kernel.sum(), mode="valid")
    expected = fine.reshape(11, 2, 13, 2).sum(axis=(1, 3))
    observed = render(grid(11, 13), point, psf=kernel, psf_oversample=2).data
    np.testing.assert_allclose(observed, expected, atol=1e-15)
    np.testing.assert_array_equal(observed == 0, expected == 0)


@pytest.mark.parametrize("profile", ["point", "gaussian"])
def test_fine_psf_approaches_continuous_blur_for_offset_compact_sources(profile):
    image = grid(11, 13)
    sx = 0.65
    model = {"p": {"profile": profile, "x0": 0.33, "y0": -0.21}}
    if profile == "gaussian":
        model["p"]["sigma"] = 0.21
    width = np.hypot(sx, model["p"].get("sigma", 0))
    expected = np.outer(np.diff(ndtr((image.y_edges + 0.21) / width)), np.diff(ndtr((image.x_edges - 0.33) / width)))
    errors = []
    for sampling in (1, 4, 8):
        psf = gaussian_psf(sigma=sampling * sx, size=10 * sampling + 1)
        data = render(image, model, psf=psf, psf_oversample=sampling).data
        errors.append(np.abs(data - expected).sum())
        assert data.sum() == pytest.approx(1.0, abs=1e-8)
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.008 and errors[2] < errors[0] / 5


@pytest.mark.parametrize("sampling", [0, -2, 1.5, True, 2])
def test_fine_psf_requires_integer_scale_and_a_supplied_kernel(sampling):
    with pytest.raises(ValueError, match="psf_oversample"):
        render(grid(), "point", psf=None if sampling == 2 else np.ones((3, 3)), psf_oversample=sampling)


@pytest.mark.parametrize("q,angle,i,j", [(1.0, 0.0, 12, 21), (0.38, 41.0, 19, 20), (0.08, -23.4, 8, 21)])
def test_faint_gaussian_count_means_do_not_vanish_on_reflection(q, angle, i, j):
    image = grid(25, 25)
    data = render(image, {"p": {"profile": "gaussian", "sigma": 1.0, "pa": angle, "q": q}}).data
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    sx = np.hypot(c, q * s)
    conditional = q / sx
    slope = c * s * (1 - q * q) / sx**2
    left, right = image.x_edges[j : j + 2]
    lo, hi = image.y_edges[i : i + 2]

    def integrand(x):
        a, b = (lo - slope * x) / conditional, (hi - slope * x) / conditional
        probability = ndtr(b) - ndtr(a) if a < 0 else ndtr(-a) - ndtr(-b)
        return probability * np.exp(-0.5 * (x / sx) ** 2) / (np.sqrt(2 * np.pi) * sx)

    expected = quad(integrand, left, right, epsabs=0, epsrel=1e-10)[0]
    assert 0 < expected < 1e-13
    for value in (data[i, j], data[-1 - i, -1 - j]):
        assert value == pytest.approx(expected, rel=1e-8, abs=0)


@pytest.mark.parametrize("span", [0.011, 0.065, 0.21, 0.4])
def test_resolved_gaussian_uses_both_axis_orientations_in_faint_pixels(span):
    # Test a tiny cell in the far wing against a one-dimensional marginal.
    q, pa = 0.15, 39.0
    c, s = np.cos(np.deg2rad(pa)), np.sin(np.deg2rad(pa))
    sx, sy = np.hypot(c, q * s), np.hypot(s, q * c)
    rho = (1 - q * q) * c * s / (sx * sy)
    width = q / (sx * sy)
    h = 5.9
    k = h * rho + 2.8 * width
    dx, dy = span * width, 0.68 * width

    def marginal(x):
        a = (k - rho * x) / width
        return np.exp(-0.5 * x * x) * (ndtr(-a) - ndtr(-a - dy / width)) / np.sqrt(2 * np.pi)

    expected = quad(marginal, h, h + dx, epsabs=0, epsrel=1e-10)[0]
    edges_x, edges_y = sx * np.array([h, h + dx]), sy * np.array([k, k + dy])
    for x, y, angle in ((edges_x, edges_y, pa), (edges_y, edges_x, 90 - pa)):
        template0 = ImageData(np.zeros((1, 1)), extent=(x[1], x[0], y[0], y[1]))
        source = {"profile": "gaussian", "x0": 0, "y0": 0, "q": q, "pa": angle, "sigma": 1}
        value = render(template0, {"p": source}).data[0, 0]
        assert value == pytest.approx(expected, abs=0, rel=2e-9)


def test_gaussian_pixel_integrals_and_reversed_mixed_axes():
    im = ImageData(np.zeros((6, 8)), extent=(4, -4, -1500, 1500), x_units="kpc", y_units="pc")
    source = {"star": {"profile": "gaussian", "sigma": 1.2, "q": 0.71, "x0": 1.1, "y0": -0.2, "flux": 240}}
    out = render(im, source, order=5)
    dx = np.diff(erf((im.x_edges - 1.1) / (np.sqrt(2) * 1.2)))
    dy = np.diff(erf((im.y_edges * 0.001 + 0.2) / (np.sqrt(2) * 1.2 * 0.71)))
    expected = 60 * np.abs(np.outer(dy, dx))
    np.testing.assert_allclose(out.data, expected, rtol=1e-7)
    assert out.extent == im.extent
    assert out.data.sum() < 240
    sb = render(im, source, order=5, surface_brightness=True)
    np.testing.assert_allclose(sb.data * 0.5, out.data)


@pytest.mark.parametrize(
    "component",
    [
        {"profile": "exponential", "h": 0.8},
        {"profile": "broken_exponential", "h": 1.5, "h_outer": 0.7, "rb": 3, "width": 0.4},
        {"profile": "sersic", "re": 0.9, "n": 1.2},
        {"profile": "core_sersic", "re": 1.2, "n": 1.4, "rb": 0.5, "gamma": 0.8, "alpha": 4},
        {"profile": "ferrers", "a": 4, "alpha": 1.5},
        {"profile": "ring", "r0": 4, "sigma": 0.4},
        {"profile": "lens", "a": 3},
        {"profile": "gaussian", "sigma": 1.5, "boxiness": 1.1, "fourier": [(3, 0.09, 20)]},
    ],
)
def test_integral_is_total_flux_not_peak_or_aperture(component):
    im = grid(131, 143, 0.23)
    cfg = dict(component, flux=1.7, pa=38, q=0.59, x0=0.12, y0=-0.07)
    data = render(im, {"c": cfg}, order=4).data
    assert np.isfinite(data).all() and np.min(data) >= 0
    assert data.sum() == pytest.approx(1.7, rel=3e-4)
    small = render(grid(7, 7, 0.23), {"c": cfg}, order=4).data
    np.testing.assert_allclose(small, data[62:69, 68:75], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("angle", [0, 31, -52])
@pytest.mark.parametrize("offset", [0.0, 0.13])
def test_thin_gaussian_against_conditional_normal_integral(angle, offset):
    im = ImageData(np.zeros((6, 8)), extent=(4, -4, -3, 3))
    q, sigma = 0.05, 1.2
    model = {"k": {"profile": "gaussian", "sigma": sigma, "q": q, "pa": angle, "x0": offset, "y0": -offset}}
    prediction = render(im, model).data
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    sx = sigma * np.hypot(c, q * s)
    slope = (sigma / sx) ** 2 * c * s * (1 - q * q)
    conditional = q * sigma**2 / sx
    for i, j in np.ndindex(im.shape):
        left, right = sorted(im.x_edges[j : j + 2] - offset)
        low, high = im.y_edges[i : i + 2] + offset

        def marginal(x, low=low, high=high):
            z = slope * x
            py = ndtr((high - z) / conditional) - ndtr((low - z) / conditional)
            return py * np.exp(-0.5 * (x / sx) ** 2) / (np.sqrt(2 * np.pi) * sx)

        exact = quad(marginal, left, right, epsabs=1.0e-13)[0]
        assert prediction[i, j] == pytest.approx(exact, abs=1.0e-12)


@pytest.mark.parametrize("q,sigma,pa", [(0.01, 0.02, 17), (0.05, 0.23, 31), (0.4, 0.08, 79)])
def test_narrow_ring_against_independent_half_plane_integral(q, sigma, pa):
    im = grid(35, 43)
    source = {"profile": "ring", "r0": 7.0, "sigma": sigma, "x0": 0.25, "y0": 0.17, "pa": pa, "q": q}
    data = render(im, {"inner": source}).data
    # At fixed circularized radius r, projected X is x0 + h*r*cos(theta)
    # for a uniform azimuth. Integrate this angular fraction over the shell.
    h = np.hypot(np.cos(np.deg2rad(pa)), q * np.sin(np.deg2rad(pa)))
    cut = im.x_edges[24] - source["x0"]

    def marginal(t):
        r = 7.0 + t * sigma
        below = 1 - np.arccos(np.clip(cut / (h * r), -1.0, 1.0)) / np.pi
        return below * r * np.exp(-0.5 * t * t)

    target = quad(marginal, -8, 8, epsabs=1.0e-11)[0] / (7.0 * np.sqrt(2 * np.pi))
    assert data[:, :24].sum() == pytest.approx(target, abs=1.0e-9)
    assert data.sum() == pytest.approx(1.0, abs=1.0e-9)


@pytest.mark.parametrize(
    "profile",
    [
        {"profile": "sersic", "n": 0.25, "re": 0.05},
        {"profile": "ferrers", "a": 0.3, "alpha": 0.18},
        {"profile": "lens", "a": 0.25},
    ],
)
def test_compact_ellipse_does_not_disappear_between_detector_nodes(profile):
    model = {"tiny": dict(profile, q=0.01, pa=19)}
    out = render(grid(7, 7), model)
    assert out.data[3, 3] == pytest.approx(1.0, abs=1.0e-10)
    assert out.data.sum() == pytest.approx(1.0, abs=1.0e-10)


def test_subpixel_point_and_off_detector_psf_support():
    im = grid(7, 9)
    psf = np.array([[0, 1, 0], [1, 2, 3], [1, 0, 0]], dtype=float)
    out = render(im, {"p": {"profile": "point", "x0": 0.25, "y0": 0, "flux": 8}}, psf=psf)
    truth = np.zeros_like(im.data)
    truth[2:5, 3:6] = psf * 0.75
    truth[2:5, 4:7] += psf * 0.25
    np.testing.assert_allclose(out.data, truth, atol=1e-12)
    outside = render(im, {"p": {"profile": "point", "x0": -5, "y0": 0, "flux": 8}}, psf=psf)
    assert outside.data.sum() == pytest.approx(3)


def test_uneven_pixel_area_and_psf_rejection():
    im = ImageData(np.zeros((2, 3)), x_edges=[0, 0.5, 1, 4], y_edges=[-2, 0, 1])
    cfg = {"star": {"profile": "gaussian", "sigma": 1, "x0": 0, "y0": 0, "flux": 1}}
    flux = render(im, cfg, order=6)
    np.testing.assert_allclose(
        render(im, cfg, order=6, surface_brightness=True).data * np.outer([2, 1], [0.5, 0.5, 3]), flux.data
    )
    with pytest.raises(ValueError, match="uniform"):
        render(im, cfg, psf=gaussian_psf(fwhm=1))
