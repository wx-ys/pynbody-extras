"""Independent radial normalizations, limiting laws and nontrivial recovery."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gammaincinv, roots_genlaguerre

from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import fit, render
from pynbodyext.imaging.photometry._profiles import law


@pytest.mark.parametrize(
    "shape",
    [
        {"profile": "ferrers", "a": 1.4, "alpha": 1.5},
        {"profile": "core_sersic", "re": 0.3, "n": 3, "rb": 0.05, "alpha": 10, "gamma": 1.7},
    ],
)
def test_shape_fit_can_leave_an_initial_ellipse(shape):
    template = ImageData(np.zeros((17, 17)), extent=(-8.5, 8.5, -8.5, 8.5))
    pars = {**shape, "pa": 31, "q": 0.3, "x0": 0.3, "y0": 0.29}
    truth = render(template, {"b": {**pars, "boxiness": 0.6, "flux": 1000}}, order=12)
    fixed = {f"b.{k}": v for k, v in pars.items() if k != "profile"}
    trial = fit(truth, {"b": {**pars, "boxiness": 0.0}}, fixed=fixed, variance=0.1)
    assert trial.success
    assert trial.params["b.boxiness"] == pytest.approx(0.6, abs=2e-4)
    assert trial.params["b.flux"] == pytest.approx(1000, rel=1e-5)
    assert trial.score < 1e-4


@pytest.mark.parametrize("box", [-0.9, 0.6, 4.0])
def test_subpixel_fourier_shape_matches_independent_half_plane(box):
    # An off-centre Gaussian with an odd mode sends unequal fractions to
    # opposite sides. Integrate over source azimuth, independent of pixels.
    pa, q, sigma, x0 = np.radians(31), 0.02, 0.04, 0.018
    p = 2 + box

    def weight(t, left):
        x, y = np.cos(t), np.sin(t)
        w = (abs(x) ** p + abs(y) ** p) ** (1 / p) * (1 + 0.17 * np.cos(3 * (t - np.radians(22))))
        g = np.cos(pa) * x - q * np.sin(pa) * y
        if not left:
            return 1 / w**2
        return 0 if g >= 0 else np.exp(-0.5 * (x0 * w / (g * sigma)) ** 2) / w**2

    def total(left):
        return quad(
            weight,
            0,
            2 * np.pi,
            args=(left,),
            points=np.arange(1, 4) * np.pi / 2,
            epsabs=1e-12,
            epsrel=1e-11,
            limit=400,
        )[0]

    template = ImageData(np.zeros((5, 6)), extent=(-3, 3, -2.5, 2.5))
    source = {
        "profile": "gaussian",
        "sigma": sigma,
        "pa": 31,
        "q": q,
        "x0": x0,
        "y0": 0.29,
        "boxiness": box,
        "fourier": [(3, 0.17, 22)],
    }
    img = render(template, {"a": source})
    assert np.sum(img.data) == pytest.approx(1, abs=2e-8)
    assert np.sum(img.data[:, :3]) == pytest.approx(total(True) / total(False), abs=2e-8)


@pytest.mark.parametrize("gamma", [0.0, 0.7, 1.9])
@pytest.mark.parametrize("n,re,rb,alpha", [(0.3, 0.6, 3.0, 0.3), (4.0, 2.0, 1.0, 5.0), (8.0, 4.0, 0.1, 8.0)])
def test_core_normalization_against_generalized_laguerre(n, re, rb, alpha, gamma):
    # Change variable to t=k*((1+(r/rb)**alpha)**(1/(alpha*n))-1).
    # Extract the t**(d-1) exp(-t) weight. This also resolves the regime
    # where quadrature in r misses the entire peak of an unresolved core.
    k = gammaincinv(2 * n, 0.5) * (rb / re) ** (1 / n)
    d = (2 - gamma) / alpha
    t, w = roots_genlaguerre(150, d - 1)
    u = np.log1p(t / k)
    log_factor = (d - 1) * np.log(np.expm1(alpha * n * u) / t) + (n * (gamma + alpha) - 1) * u
    reference = rb**2 * n / k * np.dot(w, np.exp(log_factor))
    params = {"n": n, "re": re, "rb": rb, "alpha": alpha, "gamma": gamma}
    core = law("core_sersic", params, None)
    assert core.moment == pytest.approx(reference, rel=1.0e-9, abs=0.0)
    if n == 0.3:
        source = dict(profile="core_sersic", **params, q=0.06, pa=32)
        data = render(ImageData(np.zeros((5, 5))), {"s": source}).data
        assert data[2, 2] == pytest.approx(1.0, abs=1.0e-9)


@pytest.mark.parametrize("h,h_outer,rb,width", [(3.0, 0.5, 6.0, 0.02), (0.5, 3.0, 1.0, 0.4), (8.0, 2.0, 3.5, 4.0)])
def test_broken_disk_enclosed_and_infinite_radial_moments(h, h_outer, rb, width):
    p = law("broken_exponential", {"h": h, "h_outer": h_outer, "rb": rb, "width": width}, None)

    def moment(r):
        join = width * (1 / h - 1 / h_outer)
        exponent = -r / h + join * np.logaddexp(0.0, (r - rb) / width)
        return r * np.exp(exponent) / (1 + np.exp(-rb / width)) ** join

    inside = quad(moment, 0, rb, epsabs=0)[0]
    outside = quad(moment, rb, np.inf, epsabs=0)[0]
    assert p.moment == pytest.approx(inside + outside, rel=1.0e-8)
    assert p.enclosed(np.asarray([rb]))[0] == pytest.approx(inside / p.moment, rel=1.0e-8)


@pytest.mark.parametrize(
    "first,second",
    [
        (
            {"profile": "core_sersic", "n": 3, "re": 2.1, "alpha": 1 / 3, "gamma": 0, "rb": 4.0},
            {"profile": "sersic", "n": 3, "re": 2.1},
        ),
        (
            {"profile": "broken_exponential", "h": 2.5, "h_outer": 2.5, "rb": 3, "width": 0.4},
            {"profile": "exponential", "h": 2.5},
        ),
        ({"profile": "lens", "a": 5.0}, {"profile": "ferrers", "a": 5.0, "alpha": 1.0}),
        ({"profile": "sersic", "n": 1, "re": 2 * gammaincinv(2, 0.5)}, {"profile": "exponential", "h": 2.0}),
    ],
)
def test_limiting_laws_agree_on_the_same_detector(first, second):
    im = ImageData(np.zeros((25, 29)))
    a, b = [render(im, {"s": dict(p, q=0.5, pa=35, x0=14.2, y0=12.1)}, order=12) for p in (first, second)]
    np.testing.assert_allclose(a.data, b.data, atol=3.0e-8, rtol=1.0e-6)


@pytest.mark.parametrize(
    "shape",
    [
        {"profile": "broken_exponential", "h": 3, "h_outer": 1.35, "rb": 6, "width": 0.65},
        {"profile": "core_sersic", "re": 3, "n": 2.5, "rb": 1.3, "gamma": 0.5, "alpha": 4.0},
        {"profile": "ring", "r0": 6, "sigma": 0.5},
        {"profile": "lens", "a": 5},
        {"profile": "gaussian", "sigma": 2, "boxiness": 0.3, "fourier": [(3, 0.05, 0.0)]},
        {"profile": "ferrers", "a": 5, "alpha": 0.35},
    ],
)
def test_profile_recovery_from_displaced_start(shape):
    im = ImageData(np.zeros((29, 35)), extent=(-17.5, 17.5, -14.5, 14.5))
    psf = gaussian_psf(fwhm=1.5)
    source = dict(shape, q=0.65, pa=28, flux=250.0, x0=0.2, y0=-0.4)
    data = render(im, {"src": source}, psf=psf, order=10)
    truth = {k: v for k, v in source.items() if isinstance(v, (float, int))}
    initial = {**source, **{k: v * 0.9 for k, v in truth.items()}}
    result = fit(data, {"src": initial}, psf=psf, order=3, variance=0.0001)
    assert result.success
    assert result.params == pytest.approx({"src." + k: v for k, v in truth.items()}, rel=5.0e-5)
