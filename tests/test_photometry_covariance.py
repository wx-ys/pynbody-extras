"""Independent generalized least squares and detector noise references."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import compare, fit, recover, render


def periodic(shape):
    # Unequal row and column lengths, including a diagonal correlation.
    y, x = [np.fft.fftfreq(n) * (2 * np.pi) for n in shape]
    return 2 + 0.8 * np.cos(y[:, None] + x) + 0.5 * np.cos(x)


def matrix(power):
    row, col = np.indices(power.shape).reshape(2, -1)
    return np.fft.ifft2(power).real[row[:, None] - row, col[:, None] - col]


@pytest.mark.parametrize("shape", [(5, 6), (6, 5), (5, 7)])
@pytest.mark.parametrize("missing", [0, 3, 19])
def test_valid_gaussian_marginal_matches_direct_gls(shape, missing):
    rng = np.random.default_rng(87)
    power = periodic(shape)
    cov = matrix(power)
    detector = ImageData(np.zeros(shape), units="Msol")
    psf = gaussian_psf(fwhm=1.4)
    basis = render(detector, {"point": {"profile": "point", "x0": 2.1, "y0": 3.4}}, psf=psf).data
    image = detector.with_data(3 + basis * 130 + rng.normal(size=shape))
    mask = np.ones(shape, bool)
    mask.flat[rng.choice(mask.size, missing, replace=False)] = False
    if missing:
        image.data.flat[0] = np.nan
    valid = mask & np.isfinite(image.data)
    selected = cov[np.ix_(valid.ravel(), valid.ravel())]
    design = np.column_stack((basis[valid], np.ones(valid.sum())))
    precision = np.linalg.inv(selected)
    uncertainty = np.linalg.inv(design.T @ precision @ design)
    estimate = uncertainty @ design.T @ precision @ image.data[valid]
    residual = image.data[valid] - design @ estimate
    score = residual @ precision @ residual
    logdet = np.linalg.slogdet(selected)[1]
    opts = {"fixed": {"point.x0": 2.1, "point.y0": 3.4}, "mask": mask, "sky": True, "psf": psf}
    for noise in ({"covariance": cov}, {"noise_power": power}):
        result = fit(image, "point", **noise, **opts)
        assert result.objective == "gaussian" and result.success
        assert result.n_pixels == valid.sum() and result.dof == valid.sum() - 2
        assert result.score == pytest.approx(score, rel=2e-12)
        assert result.log_likelihood == pytest.approx(
            -0.5 * (score + logdet + valid.sum() * np.log(2 * np.pi)), rel=1e-12
        )
        indices = [result.names.index(k) for k in ("point.flux", "sky.level")]
        np.testing.assert_allclose([result.params[k] for k in ("point.flux", "sky.level")], estimate, rtol=1e-11)
        np.testing.assert_allclose(result.covariance[np.ix_(indices, indices)], uncertainty, rtol=1e-7)
        assert result.band.noise["logdet"] == pytest.approx(logdet, abs=1e-12)
        assert result.band.noise["probe_error"] < 2e-12
        direct = fit(image, "point", **noise, **opts, backend="joint")
        assert compare(result, direct)["delta_score"] == pytest.approx(0, abs=1e-9)
        np.testing.assert_allclose(direct.model.data, result.model.data, rtol=1e-6)
    if missing:
        wrong = np.linalg.inv(cov)[np.ix_(valid.ravel(), valid.ravel())]
        assert not np.isclose(residual @ wrong @ residual, score)


def test_correlated_data_units_mask_and_comparison_identity():
    image = ImageData(np.arange(12.0).reshape(3, 4), units="1e3 Msol")
    power = periodic(image.shape)
    settings = {"fixed": {"point.x0": 1.5, "point.y0": 1.5}}
    for key, array in [("noise_power", power), ("covariance", matrix(power))]:
        a = fit(image, "point", **settings, **{key: array})
        b = fit(image, "point", **settings, **{key: SimArray(1e6 * array, "Msol^2")})
        assert b.score == pytest.approx(a.score)
        with pytest.raises(ValueError, match="same data"):
            compare(a, fit(image, "point", **settings, **{key: 2 * array}))
        with pytest.raises(ValueError, match="units"):
            fit(image, "point", **settings, **{key: SimArray(array, "kpc")})
    # Only the included submatrix is needed. Bad rows in excluded pixels are never fit.
    cov = matrix(power)
    cov[0, :] = cov[:, 0] = np.nan
    assert fit(image, "point", covariance=cov, mask=image.data > 0, **settings).success


@pytest.mark.parametrize(
    "settings",
    [
        {"variance": 1, "covariance": np.eye(6)},
        {"noise_power": np.ones((2, 3)), "covariance": np.eye(6)},
        {"covariance": np.ones((6, 6))},
        {"covariance": np.eye(5)},
        {"covariance": np.tri(6)},
        {"covariance": np.eye(6) * -1},
        {"covariance": np.eye(6), "objective": "poisson"},
        {"noise_power": np.ones((3, 2))},
        {"noise_power": np.arange(6).reshape(2, 3) + 1},
        {"noise_power": np.zeros((2, 3))},
        {"noise_power": np.ones((2, 3), complex)},
        {"noise_power": np.full((2, 3), np.inf)},
        {"noise_power": np.ones((2, 3)), "objective": "linear"},
    ],
)
def test_invalid_covariance_is_not_regularized_or_silently_ignored(settings):
    with pytest.raises(ValueError):
        fit(ImageData(np.ones((2, 3))), "point", **settings)


@pytest.mark.parametrize("form", ["covariance", "noise_power"])
def test_matched_recovery_uses_one_factor_per_band_and_preserves_gaps(monkeypatch, form):
    import pynbodyext.imaging.photometry._covariance as noise

    power = periodic((3, 4))
    cov = matrix(power)
    pixels = np.zeros(power.shape)
    pixels[1, 2] = 75
    pixels[0, 0] = np.nan
    im = ImageData(pixels)
    settings = {form: power if form == "noise_power" else cov}
    fixed = {"point.x0": 2.5, "point.y0": 1.5}
    counter = 0
    original = noise._chol

    def track(a):
        nonlocal counter
        counter += 1
        return original(a)

    monkeypatch.setattr(noise, "_chol", track)
    estimates = []
    samples = []
    for pair in recover(im, {"one": "point", "two": "point"}, draws=192, seed=31, fixed=fixed, **settings):
        result = pair["one"]
        assert pair["two"].fingerprint == result.fingerprint
        assert result.n_pixels == 11
        estimates.append(result.params["point.flux"])
        samples.append((result.model.data + result.residual.data - pixels).ravel()[1:])
    assert counter == 1
    std = 1 / np.sqrt(np.linalg.inv(cov[1:, 1:])[5, 5])
    assert result.stderr["point.flux"] == pytest.approx(std, rel=1e-8)
    assert np.std(estimates) == pytest.approx(std, rel=0.2)
    samples = np.array(samples)
    # Positive covariance across adjacent columns, including the periodic seam.
    empirical = np.cov(samples.T)
    assert np.mean(np.diag(empirical)) == pytest.approx(2, rel=0.1)
    assert np.mean([empirical[k, k + 1] for k in (0, 1, 3, 4, 5, 7, 8, 9)]) == pytest.approx(0.25, abs=0.15)
    assert np.mean([empirical[k, k + 3] for k in (3, 7)]) == pytest.approx(0.25, abs=0.22)


def test_ill_conditioned_masked_whitening_is_orthogonal_to_missing_columns():
    from pynbodyext.imaging.photometry._covariance import whitening

    rng = np.random.default_rng(0)
    shape = (7, 6)
    image = ImageData(np.zeros(shape))
    y, x = np.indices(shape)
    z = rng.random(shape)
    z = np.maximum(z, z[-y, -x])
    power = 1e9 ** ((z - z.min()) / np.ptp(z))
    valid = rng.permutation(power.size).reshape(shape) < 22
    data = rng.normal(size=(22, 6))
    op = whitening(image, valid, None, power)
    white = op.whiten(data)
    # At the minimizing completion no variation on a missing pixel may
    # reduce the quadratic. Test the entire subspace, independently by QR.
    directions = matrix(power**-0.5)[:, ~valid.ravel()]
    basis, _ = np.linalg.qr(directions)
    assert np.linalg.norm(basis.T @ white) < 1e-11 * np.linalg.norm(white)
    np.testing.assert_allclose(op.whiten(data[:, 1]), white[:, 1], atol=1e-14, rtol=1e-10)
    direct = matrix(power)[np.ix_(valid.ravel(), valid.ravel())]
    gram = data.T @ np.linalg.solve(direct, data)
    assert np.linalg.norm(white.T @ white - gram) < 1e-10 * np.linalg.norm(gram)
    assert abs(op.logdet - np.linalg.slogdet(direct)[1]) < 1e-7
    assert op.info["refined"] is True
    for keep, spectrum in ((np.ones(shape, bool), power), (valid, periodic(shape))):
        assert whitening(image, keep, None, spectrum).info["refined"] is False


def test_large_periodic_case_bounds_storage_and_reports_error(monkeypatch):
    import pynbodyext.imaging.photometry._covariance as noise

    image = ImageData(np.ones((128, 257)))
    power = periodic(image.shape)
    mask = np.ones(image.shape, bool)
    mask.flat[::1000] = False
    original = noise._chol

    def small(a):
        assert a.shape == ((~mask).sum(),) * 2
        return original(a)

    monkeypatch.setattr(noise, "_chol", small)
    result = fit(image, "point", fixed={"point.x0": 2.5, "point.y0": 1.5}, noise_power=power, mask=mask)
    assert result.band.noise["probe_error"] < 1e-11
    assert result.band.noise["method"] == "periodic_fft"
    with pytest.raises(ValueError, match="missing"):
        fit(image, "point", noise_power=power, mask=np.indices(mask.shape)[1] % 2 == 0)
    with pytest.raises(ValueError, match="valid pixels"):
        fit(image, "point", covariance=np.eye(3))


def test_bands_share_shape_with_distinct_correlated_responses():
    image = ImageData(np.zeros((8, 7)))
    expected = render(image, {"disk": {"profile": "exponential", "h": 1.25, "q": 0.55, "pa": 27, "flux": 120}})
    mask = np.ones(image.shape, dtype=bool)
    mask[0, :2] = False
    power = periodic(mask.shape)
    settings = {"noise_power": {"g": power, "r": 2 * power}, "mask": {"g": mask, "r": None}}
    bands = {"g": expected, "r": expected.with_data(expected.data * 4)}
    best = fit(bands, "disk", **settings)
    assert best.success and best.n_pixels == 2 * mask.size - 2
    assert best.params["disk.h"] == pytest.approx(1.25)
    assert best.params["disk.flux@r"] == pytest.approx(480)
    assert best.bands["g"].noise["missing"] == 2
    assert best.bands["r"].noise["missing"] == 0
    noisy = next(recover(bands, {"disk": "disk"}, seed=30, **settings))["disk"]
    covariance = {"g": matrix(power), "r": matrix(2 * power)}
    dense = next(recover(bands, {"disk": "disk"}, seed=30, covariance=covariance, mask=settings["mask"]))["disk"]
    assert noisy.success and dense.success
    assert dense.bands["r"].noise["logdet"] == pytest.approx(noisy.bands["r"].noise["logdet"])
