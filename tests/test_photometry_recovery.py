"""Repeated sampling, null cases, surface-density units and sharp central pixels."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gammainc, gammaincinv

from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import compare, fit, recover, render


@pytest.mark.parametrize("n,re", [(0.3, 0.1), (4, 0.1), (8, 0.1), (12, 0.5)])
def test_central_sersic_pixel_matches_independent_polar_integral(n, re):
    # The boundary of a square in the first octant is r=0.5/cos(theta).
    b = gammaincinv(2 * n, 0.5)
    expected = 4 / np.pi * quad(lambda t: gammainc(2 * n, b * (0.5 / np.cos(t) / re) ** (1 / n)), 0, np.pi / 4)[0]
    im = render(ImageData(np.zeros((3, 3))), {"s": {"profile": "sersic", "re": re, "n": n}})
    assert im.data[1, 1] == pytest.approx(expected, rel=1.0e-5)


def test_auto_mass_surface_and_mixed_axis_coordinate_units():
    im = ImageData(
        np.zeros((13, 15)), extent=(-3.75, 3.75, -3250, 3250), x_units="kpc", y_units="pc", units="Msol kpc^-2"
    )
    model = {"disk": {"profile": "exponential", "h": 1.4, "q": 0.6, "flux": 3.0e9}}
    out = render(im, model)
    r = fit(out, "disk")
    assert r.surface_brightness and r.kind == "mass" and r.band.flux_unit == "Msol"
    assert r.params["disk.flux"] == pytest.approx(3.0e9)
    assert r.band.aperture_flux["disk"] == pytest.approx(np.sum(out.data) * 0.25)
    with pytest.raises(ValueError, match="mass"):
        fit(out, objective="poisson")
    with pytest.raises(ValueError, match="mass"):
        fit(out, surface_brightness=False)
    with pytest.raises(ValueError, match="length"):
        fit(ImageData(out.data, units="Msol kpc^-2"))
    with pytest.raises(ValueError, match="mass"):
        fit(ImageData(np.ones((5, 5)), units="Msol"), objective="poisson")


def test_common_draw_and_conditional_bootstrap():
    psf = gaussian_psf(fwhm=2.1)
    true = render(ImageData(np.zeros((11, 13))), {"p": {"profile": "point", "flux": 120}}, psf=psf, background=3)
    fixed = {"p.x0": 6.5, "p.y0": 5.5}
    models = {"injected": {"p": {"profile": "point"}}, "extended": {"p": {"profile": "gaussian", "sigma": 1.0}}}
    opts = {"psf": psf, "variance": 1.0, "background": 3, "seed": 11, "draws": 2, "fixed": fixed}
    series = list(recover(true, models, **opts))
    for draw in series:
        a, b = draw.values()
        np.testing.assert_allclose(a.model.data + a.residual.data, b.model.data + b.residual.data)
        assert compare(a, b)["delta_score"] == pytest.approx(b.score - a.score)
    first, second = (draw["injected"] for draw in series)
    assert first.fingerprint != second.fingerprint
    assert first.fingerprint == next(recover(true, models, **opts))["injected"].fingerprint
    # This fit is linear. Compare both formal uncertainty and repeated scatter
    # with the known weighted amplitude variance.
    uncertainty = 1.0 / np.sqrt(np.sum(psf**2))
    assert first.stderr["p.flux"] == pytest.approx(uncertainty)
    sims = recover(true, {"point": models["injected"]}, **{**opts, "draws": 96})
    flux = np.array([t["point"].params["p.flux"] for t in sims])
    assert np.mean(flux) == pytest.approx(120, abs=0.4 * uncertainty)
    assert np.std(flux, ddof=1) == pytest.approx(uncertainty, rel=0.25)


def test_count_recovery_uses_raw_noisy_mean_and_retains_failed_fits():
    image = ImageData(np.array([[1.2, 28.5, 3.0]]))
    candidates = {"point": "point"}
    r = next(recover(image, candidates, objective="poisson", background=0.5, seed=21, max_nfev=1))["point"]
    np.testing.assert_allclose(r.model.data + r.residual.data, np.random.default_rng(21).poisson(image.data))
    assert not r.success and "failed_start" in r.flags
    with pytest.raises(ValueError, match="variance"):
        next(recover(image, candidates))


def test_no_information_zero_mean_outside_psf_support():
    fixed = {"point.x0": 1.5, "point.y0": 0.5}
    image = ImageData(np.array([[2.0, 0.0, 0.0]]))
    r = fit(image, "point", objective="poisson", fixed=fixed)
    assert np.isinf(r.score) and not r.success
    assert r.log_likelihood == -np.inf
