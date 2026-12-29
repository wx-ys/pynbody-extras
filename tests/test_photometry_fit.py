"""Recovery, calibration, ties, projected versus joint fits and degeneracy."""

import numpy as np
import pytest
from pynbody.array import SimArray
from scipy.optimize import least_squares
from scipy.stats import norm, poisson

from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import Profile, compare, fit, render
from pynbodyext.imaging.volume import MultibandImage


def template(shape=(25, 29), units=None):
    return ImageData(np.zeros(shape), units=units)


def scene():
    return {
        "disk": {"profile": "exponential", "h": 4.6, "q": 0.68, "pa": 42, "flux": 2500},
        "bulge": {"profile": "sersic", "n": 2.6, "re": 2.1, "q": 0.84, "pa": 9, "flux": 1100},
        "bar": {"profile": "ferrers", "a": 9.0, "alpha": 2, "q": 0.3, "pa": -35, "flux": 650},
    }


def test_bar_orientation_seed_trials_and_aperture_recovery():
    psf = gaussian_psf(fwhm=2.3)
    im = render(template((35, 39)), scene(), psf=psf, background=2)
    y, x = np.indices(im.shape)
    aperture = np.hypot(y - 17, x - 19) < 7
    r = fit(im, "bulge+disk+bar", sky=True, psf=psf, variance=0.01, starts=2, aperture=aperture)
    assert r.success and r.score < 1e-9 and r.rank == 17
    assert r.dof == im.data.size - 17
    assert len(r.trials) == 2 and r.trials[r.best]["params"] == r.params
    assert r.ratios == pytest.approx({"B/T": 1100 / 4250, "D/T": 2500 / 4250, "Bar/T": 650 / 4250}, rel=1e-6)
    assert r.trials[r.best]["ratios"] == pytest.approx(r.ratios)
    samples = [t["ratios"]["Bar/T"] for t in r.trials if t["success"]]
    if len(samples) > 1:
        assert r.summary()["scatter.Bar/T"] == pytest.approx(np.std(samples, ddof=1))
    assert r.band.aperture_ratios["D/T"] < r.ratios["D/T"]
    assert r.band.aperture_flux["disk"] == pytest.approx(r.components["disk"].data[aperture].sum())
    assert r.summary()["aperture.B/T"] == r.band.aperture_ratios["B/T"]
    assert r.params["sky.level"] == pytest.approx(2, abs=1e-7)
    assert r.stderr["disk.x0"] == r.stderr["bulge.x0"] == r.stderr["bar.x0"] > 0
    assert r.covariance.shape == (17, 17)
    np.testing.assert_allclose(r.model.data, sum(a.data for a in r.components.values()) + r.band.sky.data)
    np.testing.assert_allclose(render(im, r.band.specification, psf=r.band.psf).data + r.band.sky.data, r.model.data)
    np.testing.assert_allclose(r.residual.data, 0, atol=1e-6)


def test_tied_odd_harmonic_requires_full_turn_for_start_scatter():
    from types import SimpleNamespace

    disc = {"profile": "gaussian", "x0": 4.5, "y0": 4.5, "pa": 0.0, "q": 0.7, "sigma": 1.1, "flux": 30}
    arm = {**disc, "fourier": [(3, 0.1, 22)], "flux": 10}
    model = {"disk": disc, "arm": arm}
    image = render(template((9, 9)), model)
    fixed = {
        f"{name}.{k}": v for name in model for k, v in model[name].items() if k not in ("profile", "fourier", "pa")
    }
    ends = iter((0, 1))

    def endpoints(residual, x0, *, bounds, max_nfev):
        return SimpleNamespace(x=bounds[next(ends)], success=True, nfev=1, message="Prescribed orientation")

    result = fit(
        image, model, fixed=fixed, ties={"arm.pa": "disk.pa"}, bounds={"disk.pa": (0, 180)}, starts=2, backend=endpoints
    )
    assert result.names == ("disk.pa",)
    assert result.start_scatter["disk.pa"] == pytest.approx(np.std([0, 180], ddof=1))
    assert "start_sensitive" in result.flags


def test_valid_coverage_and_unseen_major_axis_edge_are_distinct_from_aperture():
    image = ImageData(np.zeros((9, 13)), extent=(6.5, -6.5, -4.5, 4.5))
    source = {"profile": "ferrers", "x0": 0.0, "y0": 0.0, "q": 0.4, "a": 5.0, "pa": 90, "alpha": 1.5}
    psf = gaussian_psf(fwhm=1.5)
    data = render(image, {"bar": {**source, "flux": 321}}, psf=psf)
    good = np.ones(data.shape, bool)
    good[:, 6] = False
    fixed = {f"bar.{key}": value for key, value in source.items() if key != "profile"}
    result = fit(data, {"bar": source}, mask=good, fixed=fixed, psf=psf)
    assert result.success
    assert "edge_outside_frame" in result.band.component_flags["bar"]
    assert result.band.coverage["bar"] == pytest.approx(data.data[good].sum() / 321)
    assert result.summary()["coverage.bar"] < result.band.aperture_flux["bar"] / 321
    rotated = fit(data, {"bar": source}, mask=good, fixed={**fixed, "bar.pa": 0}, psf=psf)
    assert "edge_outside_frame" not in rotated.band.component_flags["bar"]
    assert np.isnan(result.start_scatter["Bar/T"])


def test_multiband_trial_role_fractions_keep_nucleus_in_denominator():
    template0 = template((9, 9))
    model = {"bulge": {"profile": "point", "x0": 2.5, "y0": 4.5}, "star": {"profile": "point", "x0": 6.5, "y0": 4.5}}
    fixed = {f"{name}.{coord}": spec[coord] for name, spec in model.items() for coord in ("x0", "y0")}

    def observed(fraction):
        values = {
            "bulge": {**model["bulge"], "flux": 100 * fraction},
            "star": {**model["star"], "flux": 100 * (1 - fraction)},
        }
        return render(template0, values)

    r = fit({"g": observed(0.8), "i": observed(0.2)}, model, fixed=fixed, starts=3)
    for trial in r.trials:
        assert trial["ratios"] == pytest.approx({"B/T@g": 0.8, "B/T@i": 0.2})
    assert r.start_scatter["B/T@i"] == pytest.approx(0.0)
    assert r.summary()["coverage.bulge@g"] == pytest.approx(1.0)


def test_variance_mask_and_projection_match_direct_nonlinear_fit():
    sigma = 0.18
    psf = gaussian_psf(fwhm=1.8)
    truth = {"disk": scene()["disk"]}
    im = render(template(units="Msol"), truth, psf=psf)
    y, x = np.indices(im.shape)
    bg = 1 + (y - 12) * 0.02 - (x - 14) * 0.04
    data = im.data + bg + np.random.default_rng(1234).normal(0, sigma, im.shape)
    data[0, 0], data[3, 1] = np.nan, 1e8
    mask = np.ones(im.shape, dtype=bool)
    mask[3, 1] = False
    kwargs = {
        "variance": SimArray(sigma**2 * 1e-6, "1e6 Msol^2"),
        "mask": mask,
        "psf": psf,
        "sky": "plane",
        "kind": "mass",
        "fixed": {"disk.pa": 42},
        "bounds": {"disk.q": (0.5, 0.8)},
    }
    r = fit(im.with_data(data), "disk", **kwargs)
    direct = fit(im.with_data(data), "disk", backend="joint", **kwargs)
    assert r.success and direct.success and r.kind == "mass" and r.n_pixels == im.data.size - 2
    assert r.backend == "projected" and r.params == pytest.approx(direct.params, rel=2e-5)
    assert r.score == pytest.approx(direct.score, rel=1e-8)
    assert r.params["disk.h"] == pytest.approx(4.6, abs=0.12)
    assert r.stderr["disk.pa"] == 0
    assert r.stderr["disk.flux"] > 0 and r.band.flux_unit == "Msol"
    assert r.params["sky.dx"] == pytest.approx(-0.04, abs=0.004)
    assert r.params["sky.dy"] == pytest.approx(0.02, abs=0.005)
    assert np.isnan(r.residual.data[3, 1]) and np.isfinite(r.model.data[3, 1])
    valid = r.band.valid
    assert r.log_likelihood == pytest.approx(norm.logpdf(data[valid], r.model.data[valid], sigma).sum())
    assert compare(direct, r)["delta_bic"] == pytest.approx(r.bic - direct.bic, abs=1e-9)
    np.testing.assert_allclose(r.covariance, direct.covariance, rtol=2e-3, atol=1e-6)


def test_multiband_separate_fluxes_shared_geometry_and_field_units():
    m = {"disk": scene()["disk"]}
    psf = {"blue": gaussian_psf(fwhm=2), "red": gaussian_psf(fwhm=3.2)}
    im = ImageData(np.zeros((28, 32)), extent=(-8, 8, -7, 7), x_units="kpc", y_units="kpc", units="Msol kpc^-2")
    blue = render(im, m, psf=psf["blue"], surface_brightness=True)
    m["disk"]["flux"] = 3700
    red = render(im, m, psf=psf["red"], surface_brightness=True)
    bands = MultibandImage({"red": red, "blue": blue})
    kwargs = {"kind": "mass", "surface_brightness": True, "psf": psf, "variance": {"blue": 0.1, "red": 0.2}}
    r = fit(bands, "disk", **kwargs)
    assert r.success and len(r.names) == 7 and r.coordinate_unit == "kpc"
    assert r.params["disk.flux@red"] == pytest.approx(3700)
    assert r.params["disk.flux@blue"] == pytest.approx(2500)
    assert r.bands["blue"].aperture_flux["disk"] == pytest.approx(blue.data.sum() * 0.25)
    assert r.bands["red"].flux_unit == "Msol"
    assert r.summary()["D/T@blue"] == 1
    with pytest.raises(ValueError, match="Select a band"):
        _ = r.model
    converted = fit({"blue": blue, "red": red.with_data(red.data, x_units="pc", y_units="pc")}, "disk", **kwargs)
    assert converted.params == pytest.approx(r.params)
    with pytest.raises(ValueError, match="edges"):
        fit(
            {
                "red": red,
                "blue": ImageData(red.data, extent=(-7, 9, -7, 7), x_units="kpc", y_units="kpc", units=red.units),
            }
        )
    with pytest.raises(ValueError, match="mix labelled"):
        fit({"red": red, "blue": red.with_data(red.data, units=None)})


def test_saved_render_uses_reference_axes_and_selected_band_calibration():
    from pynbodyext.calculate import ValueCodec

    image = ImageData(
        np.zeros((17, 19)), extent=(-9.5, 9.5, -8.5, 8.5), x_units="kpc", y_units="kpc", units="Msol kpc^-2"
    )
    model = {"disk": {"profile": "exponential", "h": 2.3, "q": 0.86, "flux": 3500}}
    blue = render(image, model)
    red = blue.with_data((0.7 * blue.data + 2) * 1.0e-6, x_units="pc", y_units="pc", units="Msol pc^-2")
    result = fit({"red": red, "blue": blue}, "disk", sky=True, order=3)
    assert result.success
    codec = ValueCodec(portable_only=True)
    restored = codec.decode(codec.encode(result))
    expected = restored.bands["red"].model.data.copy()
    # Ensure the replay computes new pixels, independent of the stored prediction.
    restored.bands["red"].model.data.fill(0)
    replay = restored.render("red")
    np.testing.assert_allclose(replay.data, expected, rtol=1.0e-10, atol=1.0e-15)
    assert replay.x_units == red.x_units and replay.units == red.units
    np.testing.assert_array_equal(replay.x_edges, red.x_edges)
    with pytest.raises(ValueError, match="band"):
        restored.render()


def test_joint_sampling_once_for_distinct_psf_footprints(monkeypatch):
    from pynbodyext.imaging.photometry._grid import Grid
    from pynbodyext.imaging.photometry._model import Component

    image = template((21, 27))
    settings = {"profile": "exponential", "h": 3.0, "x0": 1.2, "y0": 19.8, "q": 0.45, "pa": 23.0}
    fixed = {"disk." + key: v for key, v in settings.items() if key != "profile"}
    psfs = {"wide": np.ones((3, 11)), "tall": np.ones((7, 1)), "twin": np.ones((3, 11)), "clear": None}
    data = {
        name: render(image, {"disk": dict(settings, flux=(i + 1) * 20.0)}, psf=k)
        for i, (name, k) in enumerate(psfs.items())
    }
    originals = Component.template, Grid.observe
    samples, responses = [], []

    def integrate(part, grid, params):
        samples.append((len(grid.y), len(grid.x)))
        return originals[0](part, grid, params)

    def observe(grid, source):
        responses.append(source.shape)
        return originals[1](grid, source)

    monkeypatch.setattr(Component, "template", integrate)
    monkeypatch.setattr(Grid, "observe", observe)
    result = fit(data, "disk", psf=psfs, fixed=fixed)
    assert samples == [(27, 37)] and responses == samples * 3
    for name, record in result.bands.items():
        np.testing.assert_allclose(record.model.data, data[name].data, atol=1.0e-12)


def test_fine_and_detector_bands_use_distinct_responses_and_likelihoods():
    image = template((9, 11))
    kernel = gaussian_psf(sigma=1.2)
    sampling = {"g": 3, "i": 1, "r": 3}
    fixed = {"star.x0": 5.66, "star.y0": 4.54}
    targets = {band: 100 + 40 * i for i, band in enumerate(sampling)}
    model = {"star": {"profile": "point", "x0": 5.66, "y0": 4.54}}
    images = {
        band: render(
            image, {"star": dict(model["star"], flux=targets[band])}, psf=kernel, psf_oversample=s, background=2
        )
        for band, s in sampling.items()
    }
    args = {"psf": kernel, "fixed": fixed, "variance": 0.03, "sky": "plane"}
    result = fit(images, model, psf_oversample=sampling, **args)
    assert result.success and result.n_pixels == 3 * image.data.size
    assert result.dof == result.n_pixels - 12
    for band, s in sampling.items():
        assert result.bands[band].psf_oversample == s
        assert result.params[f"star.flux@{band}"] == pytest.approx(targets[band])
        np.testing.assert_allclose(result.render(band).data, images[band].data, atol=1e-11)
        measured = (images[band].data - 2).sum()
        assert result.bands[band].aperture_flux["star"] == pytest.approx(measured, abs=1e-10)
    assert result.bands["i"].aperture_flux["star"] < targets["i"]
    with pytest.raises(ValueError, match="same data"):
        compare(result, fit(images, model, **args))


def test_small_sample_correction_uses_independent_parameters_and_included_pixels():
    data = ImageData(np.array([[3, 7, 2, 3, np.nan]]))
    fixed = {"point.x0": 1.5, "point.y0": 0.5}
    simple = fit(data, "point", fixed=fixed, variance=1)
    with_sky = fit(data, "point", fixed=fixed, variance=1, sky=True)
    assert simple.aicc == pytest.approx(simple.aic + 2)
    assert with_sky.aicc == pytest.approx(with_sky.aic + 12)
    comparison = compare(simple, with_sky)
    assert comparison["delta_aicc"] == pytest.approx(comparison["delta_aic"] + 10)
    assert with_sky.summary()["aicc"] == with_sky.aicc
    too_few = fit(data, "point", fixed=fixed, objective="poisson", sky=True, mask=np.array([[1, 1, 1, 0, 0]], bool))
    assert too_few.aicc is None and too_few.aic is not None
    assert compare(too_few, too_few)["delta_aicc"] is None
    linear = fit(data, "point", fixed=fixed, kind="mass")
    assert linear.aicc is None and compare(linear, linear)["delta_aicc"] is None


@pytest.mark.parametrize("count, mean", [(1, 1e-312), (8, np.finfo(float).smallest_subnormal), (10**14, 10**14)])
def test_poisson_extreme_probabilities_match_log_space_reference(count, mean):
    import math

    data = ImageData(np.array([[count]]))
    fixed = {"point.x0": 0.5, "point.y0": 0.5, "point.flux": 0.0}
    result = fit(data, "point", fixed=fixed, objective="poisson", background=mean)
    if count < 100:
        expected = count * math.log(mean) - mean - math.lgamma(count + 1)
    else:
        # Independent leading large-count asymptote with error below 1e-14.
        expected = -0.5 * math.log(2 * math.pi * count)
    assert result.success and result.log_likelihood == pytest.approx(expected, abs=1e-10)


def test_count_likelihood_zero_pixels_and_analytic_flux_error():
    # Integer counts on three pixels, model mean [f/4, f/2, f/4].
    data = ImageData(np.array([[0, 12, 5]]))
    psf = np.array([[1, 2, 1]])
    kw = {"fixed": {"p.x0": 1.5, "p.y0": 0.5}, "psf": psf, "objective": "poisson"}
    r = fit(data, {"p": {"profile": "point"}}, **kw)
    assert r.success and r.backend == "joint"
    assert r.log_likelihood == pytest.approx(poisson.logpmf(data.data, r.model.data).sum())
    assert r.params["p.flux"] == pytest.approx(17, rel=1e-5)
    assert r.stderr["p.flux"] == pytest.approx(np.sqrt(17), rel=1e-5)
    assert r.aic == pytest.approx(2 - 2 * r.log_likelihood)
    assert r.bic == pytest.approx(np.log(3) - 2 * r.log_likelihood)
    with pytest.raises(ValueError, match="integer counts"):
        fit(data.with_data(data.data + 0.01), objective="poisson")
    with pytest.raises(ValueError, match="mass"):
        fit(data, kind="mass", objective="poisson")
    with pytest.raises(ValueError, match="variance"):
        fit(data, variance=1, objective="poisson")
    with pytest.raises(ValueError, match="positive variance"):
        fit(data, variance=0)
    with pytest.raises(ValueError, match="projection"):
        fit(data, objective="poisson", backend="projected")


def test_rank_loss_and_zero_flux_are_explicit():
    d = {"a": {"profile": "point", "role": "bulge"}, "b": {"profile": "point", "role": "bar"}}
    image = render(template(), d)
    fixed = {"a.x0": 14.5, "a.y0": 12.5}
    r = fit(image, d, fixed=fixed, shared_center=True, variance=1)
    assert r.success and r.rank == 1 and "rank_deficient" in r.flags
    assert np.isnan(r.stderr["b.flux"]) and np.isnan(r.correlation).all()
    assert np.isnan(r.band.ratio_stderr["B/T"])
    assert set(r.unidentified) == {"a.flux", "b.flux"}
    assert r.band.component_flags["a"] == ("unidentified",)
    tied = fit(image, d, fixed=fixed, shared_center=True, variance=1, ties={"a.flux": "b.flux"})
    assert tied.rank == 1 and len(tied.names) == 1
    assert tied.ties["a.flux"] == "b.flux"
    assert tied.band.ratio_stderr["Bar/T"] == 0
    assert tied.band.aperture_ratio_stderr["B/T"] == 0
    assert tied.stderr["a.flux"] == tied.stderr["b.flux"] == pytest.approx(0.5)
    assert compare(r, tied)["delta_aic"] == pytest.approx(-2)
    empty = fit(template(), d, shared_center=True, fixed=fixed)
    assert np.isnan(empty.ratios["B/T"]) and "at_bound" in empty.flags
    assert empty.log_likelihood is None and empty.aic is None and empty.bic is None
    with pytest.raises(ValueError, match="Cyclic"):
        fit(image, d, ties={"a.x0": "b.x0", "b.x0": "a.x0"})
    with pytest.raises(ValueError, match="Conflicting"):
        fit(image, d, shared_center=True, fixed={"a.x0": 1, "b.x0": 2})


def test_flux_and_aperture_ratio_uncertainties_include_free_geometry():
    image = ImageData(np.array([[12.0, 4.0, 0.0, 3.0, 1.0]]))
    model = {name: {"profile": "point", "x0": x, "y0": 0.5} for name, x in (("bulge", 0.75), ("disk", 3.75))}
    fixed = {"bulge.y0": 0.5, "disk.x0": 3.75, "disk.y0": 0.5}
    settings = {"variance": 4.0, "aperture": np.array([[True, False, False, True, True]])}
    flux = fit(image, model, fixed={**fixed, "bulge.x0": 0.75}, **settings)
    # Both templates have squared norm 0.75**2 + 0.25**2. The aperture
    # passes only three quarters of the bulge and the whole disk.
    sigma = 2 / np.hypot(0.75, 0.25)
    assert flux.params["disk.flux"] == pytest.approx(4.0)
    assert flux.ratios["B/T"] == pytest.approx(0.8)
    assert flux.band.aperture_ratios["B/T"] == pytest.approx(0.75)
    assert flux.summary()["error.B/T"] == pytest.approx(sigma * np.hypot(4, 16) / 20**2)
    assert flux.summary()["error.aperture.D/T"] == pytest.approx(sigma * np.hypot(3, 12) / 16**2)
    moved = fit(
        image, model, fixed={**fixed, "disk.flux": 4.0, "bulge.flux": 16.0}, bounds={"bulge.x0": (0.6, 0.9)}, **settings
    )
    assert moved.bounds["bulge.x0"] == pytest.approx((0.6, 0.9))
    assert moved.fixed["disk.flux"] == 4.0
    assert moved.band.ratio_stderr["B/T"] == 0
    # d(aperture B/T)/dx = -16 * 4 / (12+4)**2.
    assert moved.band.aperture_ratio_stderr["B/T"] == pytest.approx(0.25 * 2 / (16 * np.sqrt(2)))


def test_background_and_no_free_parameters():
    im = template()
    bg = np.arange(im.data.size, dtype=float).reshape(im.shape)
    f = fit(
        im.with_data(bg),
        "point",
        fixed={"point.x0": 5, "point.y0": 7, "point.flux": 0},
        background=bg,
        objective="asinh",
        softening=2,
    )
    assert f.score == 0 and f.covariance.shape == (0, 0) and f.rank == 0
    assert f.params["point.flux"] == 0 and np.isnan(f.band.fractions["point"])
    assert f.summary()["objective"] == "asinh"


def test_compatible_measurements_only():
    image = render(template(), {"disk": scene()["disk"]})
    a = fit(image, "disk", variance=0.1)
    b = fit(image, "disk", variance=0.2)
    c = fit(image, "disk", variance=0.1, max_nfev=1)
    with pytest.raises(ValueError, match="same data"):
        compare(a, b)
    assert not c.success and "not_converged" in c.flags and np.isnan(c.covariance).all()
    with pytest.raises(ValueError, match="converged"):
        compare(a, c)
    mask = np.ones(image.shape, dtype=bool)
    mask[:, 0] = False
    with pytest.raises(ValueError, match="same data"):
        compare(a, fit(image, "disk", variance=0.1, mask=mask))


def test_external_profile_residual_and_optimizer_are_direct_only():
    custom = {"round": Profile(lambda r, s: np.exp(-r / s), {"s": (2.0, 0.05, 20.0)})}
    model = {"a": {"profile": "round", "flux": 50, "q": 0.7, "pa": 22, "s": 3.0}}
    im = render(template(), model, profiles=custom)
    calls = []

    def solver(residual, x0, **options):
        calls.append(len(x0))
        return least_squares(residual, x0, **options)

    fit1 = fit(
        im, {"a": {"profile": "round"}}, profiles=custom, backend=solver, objective=lambda model, data: model - data
    )
    assert calls == [6] and fit1.backend == "custom" and fit1.success
    assert fit1.params["a.s"] == pytest.approx(3.0)
    assert fit1.log_likelihood is None and np.isnan(fit1.stderr["a.s"])
    with pytest.raises(ValueError, match="residual per valid"):
        fit(im, objective=lambda model, data: 5)
