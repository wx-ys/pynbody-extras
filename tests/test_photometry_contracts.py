"""Guard component domains, support, calibrated quantities and empty observations."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import PhotometricDecomposition
from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import Profile, compare, fit, render


def test_calibrated_shape_parameters_constraints_and_detector_background():
    template = ImageData(
        np.zeros((25, 37)), extent=(3.7, -3.7, -2500, 2500), x_units="kpc", y_units="pc", units="Msol kpc^-2"
    )
    bg = np.arange(25 * 37, dtype=float).reshape(template.shape) * 1.0e-5
    background = template.with_data(bg * 1.0e-6, units="Msol pc^-2")
    original = background.data.copy()
    physical = {
        "profile": "gaussian",
        "sigma": "500 pc",
        "q": 0.7,
        "pa": SimArray(np.pi / 6, "rad"),
        "x0": SimArray(-210.0, "pc"),
        "y0": "130 pc",
        "flux": "2.5e3 Msol",
    }
    bare = {"profile": "gaussian", "sigma": 0.5, "q": 0.7, "pa": 30.0, "x0": -0.21, "y0": 0.13, "flux": 2500.0}
    image = render(template, {"star": physical}, background=background)
    expected = render(template, {"star": bare}, background=bg)
    # Unit-table angle conversion and differences of corner CDFs in
    # the far wings are limited by the precision of the input flux per area.
    np.testing.assert_allclose(image.data, expected.data, rtol=1.0e-8, atol=2.0e-11)
    np.testing.assert_array_equal(background.data, original)
    options = {
        "fixed": {"star.y0": "130 pc", "star.pa": "30 deg"},
        "bounds": {"star.sigma": ("100 pc", "1 kpc")},
        "background": background,
    }
    r = PhotometricDecomposition({"star": {"profile": "gaussian"}}, **options).apply(image)
    assert r.success and r.params["star.flux"] == pytest.approx(2500)
    assert r.params["star.x0"] == pytest.approx(-0.21)
    assert r.bounds["star.sigma"] == pytest.approx((0.1, 1))
    assert r.fixed["star.y0"] == pytest.approx(0.13)
    with pytest.raises(ValueError, match="units"):
        render(template, {"star": dict(physical, sigma="1 s")})
    with pytest.raises(ValueError, match="unitless"):
        render(ImageData(template.data), {"star": physical})
    with pytest.raises(ValueError, match="edges"):
        render(template, {"star": bare}, background=ImageData(bg))


@pytest.mark.parametrize("centre", [1.0e6, 1.0e7])
def test_large_world_coordinates_keep_detector_scale_and_return_original_bounds(centre):
    lo, hi = centre - 1.08, centre + 1.08
    template = ImageData(np.zeros((24, 24)), extent=(lo, hi, hi, lo), x_units="arcsec", y_units="arcsec")
    truth = {
        "profile": "gaussian",
        "sigma": 0.13,
        "q": 0.42,
        "pa": 37,
        "flux": 30,
        "x0": centre + 0.032,
        "y0": centre - 0.025,
    }
    data = render(template, {"p": truth})
    seed = {"profile": "gaussian", "sigma": 0.16, "q": 0.6, "pa": 20, "x0": centre + 0.041, "y0": centre + 0.007}
    result = fit(data, {"p": seed}, variance=0.001, bounds={"p.x0": (lo, hi)})
    assert result.success and result.score < 1e-9
    assert result.bounds["p.x0"] == pytest.approx((lo, hi), rel=1e-14)
    for key in ("x0", "y0", "sigma", "q", "pa", "flux"):
        assert result.params[f"p.{key}"] == pytest.approx(truth[key], rel=0, abs=1e-6)
    assert result.trials[0]["initial"]["p.x0"] == pytest.approx(seed["x0"], rel=1e-14)


def test_background_and_variance_scalars_share_image_calibration():
    image = ImageData(np.zeros((5, 5)), units="1e3 Msol")
    expected = render(image, {"p": {"profile": "point", "flux": 3}}, background="500 Msol")
    assert expected.data[2, 2] == pytest.approx(3.5)
    result = PhotometricDecomposition(
        "point", fixed={"point.x0": 2.5, "point.y0": 2.5}, variance="4e6 Msol^2", background="500 Msol"
    ).apply(expected)
    assert result.params["point.flux"] == pytest.approx(3)
    assert result.stderr["point.flux"] == pytest.approx(2)
    with pytest.raises(ValueError, match="softening"):
        fit(expected, "point", objective="asinh", softening="5 kpc")


def test_explicit_ties_can_be_redundant_with_shared_center():
    template = ImageData(np.zeros((21, 21)))
    im = render(
        template,
        {
            "bulge": {"profile": "sersic", "re": 2, "n": 3, "q": 0.7, "pa": 45},
            "disk": {"profile": "exponential", "h": 3, "q": 0.45, "pa": 7, "flux": 3.0},
        },
    )
    result = fit(im, "bulge+disk", shared_center=True, ties={"bulge.x0": "disk.x0"}, fixed={"bulge.x0": 10.5})
    assert result.success and result.ties["bulge.x0"] == "disk.x0"
    assert result.params["disk.x0"] == 10.5
    with pytest.raises(ValueError, match="compatible"):
        fit({"i": im, "r": im}, "disk", ties={"disk.flux@i": "disk.flux@r"})
    with pytest.raises(ValueError, match="compatible"):
        fit(im, "bulge+disk", ties={"disk.flux": "bulge.re"})


def test_mask_never_modifies_psf_prediction_or_aperture():
    im = ImageData(np.zeros((21, 23)))
    psf = gaussian_psf(fwhm=2.2)
    signal = render(im, {"p": {"profile": "point", "flux": 900}}, psf=psf)
    mask = np.ones(im.shape, dtype=bool)
    mask[10, 11] = False
    variance = np.ones(im.shape)
    variance[0, 0] = np.nan
    variance[10, 11] = 0
    result = fit(
        signal, {"p": {"profile": "point"}}, mask=mask, psf=psf, variance=variance, fixed={"p.x0": 11.5, "p.y0": 10.5}
    )
    assert result.success and result.n_pixels == im.data.size - 2
    assert result.band.aperture_flux["p"] == pytest.approx(900)
    assert result.model.data[10, 11] == pytest.approx(signal.data[10, 11])
    assert np.isnan(result.residual.data[10, 11])
    other = fit(
        signal,
        {"p": {"profile": "point"}},
        mask=mask,
        psf=psf,
        variance=variance,
        aperture=mask,
        fixed={"p.x0": 11.5, "p.y0": 10.5},
    )
    assert other.band.aperture_flux["p"] < 900
    assert compare(result, other)["delta_score"] == 0.0


@pytest.mark.parametrize("profile", ["lens", "ferrers"])
def test_truncated_sources_leave_exact_zero_count_support(profile):
    template = ImageData(np.zeros((31, 31)), extent=(-15.5, 15.5, -15.5, 15.5))
    pars = {"x0": 0, "y0": 0, "a": 0.04, "q": 0.3, "pa": 47, "flux": 100}
    model = {"p": {"profile": profile, **pars}}
    prediction = render(template, model)
    assert np.count_nonzero(prediction.data) == 1
    assert prediction.data[15, 15] == pytest.approx(100)
    counts = np.zeros_like(template.data)
    counts[15, 15], counts[13, 14] = 100, 1
    fixed = {f"p.{k}": v for k, v in pars.items()}
    if profile == "ferrers":
        fixed["p.alpha"] = 1.5
    result = fit(template.with_data(counts), model, fixed=fixed, objective="poisson")
    assert not result.success and np.isinf(result.score)


@pytest.mark.parametrize("psf", [gaussian_psf(sigma=1.0), np.array([[1, 0, 0], [0, 3, 0], [1, 1, 2]])])
def test_nonzero_psf_wings_have_finite_count_likelihood(psf):
    from scipy.signal import convolve2d

    image = ImageData(np.ones((45, 49)))
    shape = {"sigma": 1.4, "q": 0.9, "pa": 17.0, "x0": 24.5, "y0": 22.5, "flux": 500.0}
    model = {"star": {"profile": "gaussian", **shape}}
    # Cover the entire PSF footprint and compare with independent direct sums.
    py, px = np.array(psf.shape) // 2
    padded = ImageData(np.zeros((45 + 2 * py, 49 + 2 * px)), extent=(-px, 49 + px, -py, 45 + py))
    source = render(padded, model)
    expected = convolve2d(source.data, psf / psf.sum(), mode="valid")
    assert np.all(expected > 0) and expected.min() < 1.0e-60
    fixed = {"star." + key: value for key, value in shape.items()}
    result = fit(image, model, psf=psf, fixed=fixed, objective="poisson")
    assert result.success
    np.testing.assert_allclose(result.model.data, expected, atol=0, rtol=2.0e-7)
    assert result.log_likelihood == pytest.approx(np.sum(np.log(expected) - expected), rel=1.0e-9)
    np.testing.assert_allclose(result.render().data, expected, atol=0, rtol=2.0e-7)


def test_positive_counts_cannot_fall_outside_a_compact_psf():
    im = ImageData(np.zeros((41, 39)))
    psf = gaussian_psf(fwhm=1.6, size=7)
    model = render(im, {"point": {"profile": "point", "flux": 30}}, psf=psf)
    good = np.ones(im.shape, dtype=bool)
    good[17:24, 16:23] = False
    assert np.count_nonzero(model.data[good]) == 0
    data = np.ones(im.shape, dtype=int)
    r = fit(
        im.with_data(data),
        "point",
        objective="poisson",
        psf=psf,
        fixed={"point.x0": 19.5, "point.y0": 20.5, "point.flux": 30},
    )
    assert not r.success and np.isinf(r.score)


def test_response_and_weak_component_diagnostics():
    im = ImageData(np.ones((5, 5)))
    settings = {"point.x0": 30.0, "point.y0": 35.0}
    absent = fit(im, "point", fixed=settings)
    assert "no_response" in absent.band.component_flags["point"]
    assert "point.flux" in absent.unidentified
    weak = fit(im, {"disk": {"profile": "point"}}, fixed={"disk.x0": 2.5, "disk.y0": 2.5}, variance=4.0)
    assert weak.summary()["flags.disk"] == ("weak_flux",)


@pytest.mark.parametrize(
    "spec",
    [
        {"profile": "unknown"},
        {"profile": "point", "q": 1},
        {"profile": "sersic", "n": 0},
        {"profile": "core_sersic", "gamma": 2},
        {"profile": "lens", "a": 0},
        {"profile": "exponential", "q": 1.1},
        {"profile": "sersic", "fourier": [(3, 0.6, 90), (2, 0.36, 0)]},
        {"profile": "sersic", "fourier": [(0, 0.1, 0)]},
        {"profile": "sersic", "boxiness": -2},
        {"profile": "gaussian", "flux": -1.0},
    ],
)
def test_invalid_model_rejected_before_solving(spec):
    with pytest.raises(ValueError):
        fit(ImageData(np.ones((5, 5))), {"c": spec})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "unknown"},
        {"objective": "unknown"},
        {"kind": "counts"},
        {"order": 0},
        {"order": 17},
        {"starts": 0},
        {"max_nfev": -1},
        {"psf": np.zeros((3, 3))},
        {"psf": [[1, 2]]},
        {"psf": [[1, -1, 1]]},
        {"psf": [[np.inf]]},
        {"mask": np.zeros((5, 5))},
        {"mask": np.ones((3, 3))},
        {"objective": "poisson", "sky": "plane"},
        {"objective": "asinh", "softening": 0},
        {"objective": "gaussian"},
        {"background": np.nan},
        {"fixed": {"disk.flux": -2}},
        {"fixed": {"disk.ab": 0}},
        {"bounds": {"disk.h": (3, 2)}},
        {"bounds": {"p.h": (3, 4)}},
        {"profiles": {"gaussian": Profile(lambda r: r, {})}},
    ],
)
def test_invalid_setting_does_not_leak_into_results(kwargs):
    with pytest.raises((TypeError, ValueError)):
        fit(ImageData(np.ones((5, 5))), "disk", **kwargs)
