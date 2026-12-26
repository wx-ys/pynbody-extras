"""Check native isophote uncertainty estimates against independent least squares."""

import numpy as np
import pytest
from native_helpers import native_module  # noqa: F401 - native fixture
from scipy.ndimage import map_coordinates

GEOMETRY = ("x0_err", "y0_err", "ellip_err", "pa_err")
HARMONICS = ("a3_err", "b3_err", "a4_err", "b4_err")
SMA = 34.7


@pytest.fixture
def pixels():
    y, x = np.indices((121, 133), dtype=float)
    c, s = np.cos(0.46), np.sin(0.46)
    u, v = x - 66.2, y - 58.75
    image = 120 * np.exp(-np.hypot(c * u + s * v, (c * v - s * u) / 0.69) / 30)
    image += np.random.default_rng(33).normal(0, 0.25, image.shape)
    image[58:69, 92:110] = np.nan  # A missing arc gives a non-diagonal normal matrix.
    return image


def _fit(native, pixels, *, sma=SMA, **settings):
    options = {
        "eps": 0.31,
        "pa": 0.46,
        "fix_center": False,
        "fix_eps": False,
        "fix_pa": False,
        "minit": 1,
        "maxit": 50,
        "conver": 0.05,
        "fflag": 0.7,
        "nclip": 0,
        "sclip": 3.0,
    }
    options.update(settings)
    ny, nx = pixels.shape
    result = native.fit_isophotes(pixels, np.arange(nx), np.arange(ny), [sma], 0, 1.0, 66.2, 58.75, **options)
    return {name: values[0] for name, values in result.items() if not name.startswith("_")}


def _sample(pixels, fit, sma=SMA, nclip=0, sclip=3.0):
    q = 1 - fit["eps"]
    start = np.clip(1.5 / sma, 0.025, 0.05)
    phi = start
    angles = []
    while phi < start + 2 * np.pi:
        angles.append(phi)
        phi += min(0.5, np.hypot(q * np.cos(phi), np.sin(phi)) / (sma * q))
    angle = np.array(angles)
    r = sma * q / np.hypot(q * np.cos(angle), np.sin(angle))
    x = fit["x0"] + r * np.cos(angle + fit["pa"])
    y = fit["y0"] + r * np.sin(angle + fit["pa"])
    values = map_coordinates(pixels, [y, x], order=1)
    valid = np.isfinite(values)
    for _ in range(nclip):
        sample = values[valid]
        valid &= np.abs(values - sample.mean()) <= sclip * sample.std(ddof=1)
    return angle[valid], values[valid], np.stack((x[valid], y[valid]))


def _weights(coords, width):
    # Dense reference on the union of both rings' contributing pixels.
    x, y = coords.astype(int)
    dx, dy = coords - (x, y)
    base = y * width + x
    indices = base[:, None] + [0, 1, width, width + 1]
    pixels, index = np.unique(indices.ravel(), return_inverse=True)
    weights = np.zeros((len(x), len(pixels)))
    weights[np.arange(len(x))[:, None], index.reshape(-1, 4)] = np.column_stack(
        ((1 - dx) * (1 - dy), dx * (1 - dy), dy * (1 - dx), dx * dy)
    )
    return weights


def _mean_noise(values, weights):
    centred = weights - weights.mean(axis=0)
    sigma = np.linalg.norm(values - values.mean()) / np.linalg.norm(centred)
    return weights.mean(axis=0) * sigma


def _harmonic_errors(values, angle, orders, weights):
    design = np.column_stack([np.ones_like(angle)] + [fn(n * angle) for n in orders for fn in (np.sin, np.cos)])
    inverse = np.linalg.pinv(design)
    coefficients = inverse @ values
    residual = values - design @ coefficients
    # Count the pixels' residual contributions after projecting away
    # every fitted column, including the lower harmonics.
    all_columns = [fn(n * angle) for n in range(1, max(orders) + 1) for fn in (np.sin, np.cos)]
    fitted = np.column_stack([np.ones_like(angle), *all_columns])
    residual_weights = weights - fitted @ (np.linalg.pinv(fitted) @ weights)
    sigma = np.linalg.norm(residual) / np.linalg.norm(residual_weights)
    return residual, sigma * np.linalg.norm(inverse @ weights, axis=1)


def test_projected_covariance_and_gradient_propagation(native, pixels):
    fit = _fit(native, pixels)
    assert fit["stop_code"] == 0 and fit["nflag"] > 0
    angle, values, coords = _sample(pixels, fit)
    assert len(angle) == fit["ndata"]
    weights = _weights(coords, pixels.shape[1])
    residual, error = _harmonic_errors(values, angle, (1, 2), weights)
    slope = abs(fit["grad"])
    q = 1 - fit["eps"]
    c, s = np.cos(fit["pa"]), np.sin(fit["pa"])
    relative = fit["grad_error"] / slope
    expected = {
        "grad_r_error": relative,
        "x0_err": np.hypot(error[2] * c, error[1] * q * s) / slope,
        "y0_err": np.hypot(error[2] * s, error[1] * q * c) / slope,
        "ellip_err": 2 * q * error[4] / (SMA * slope),
        "pa_err": 2 * q * error[3] / (SMA * slope * (1 - q**2)),
    }
    for order in (3, 4):
        residual, error = _harmonic_errors(residual, angle, (order,), weights)
        for idx, kind in enumerate(("a", "b"), 1):
            key = f"{kind}{order}"
            expected[f"{key}_err"] = np.hypot(error[idx] / (SMA * slope), fit[key] * relative)
    for key, value in expected.items():
        assert np.isfinite(value) and value > 0
        np.testing.assert_allclose(fit[key], value, rtol=1e-9, err_msg=key)


@pytest.mark.parametrize("sma,nclip", [(3.5, 0), (10.5, 2), (47.0, 0)])
def test_mean_and_gradient_include_shared_pixels(native, pixels, sma, nclip):
    settings = {"fix_center": True, "fix_pa": True, "fix_eps": True, "nclip": nclip, "sclip": 2.5}
    if nclip:
        pixels[63, 76] = 5000
    fit = _fit(native, pixels, sma=sma, **settings)
    assert fit["stop_code"] == 4 and fit["grad"] < 0
    _, inner, xy = _sample(pixels, fit, sma, nclip, 2.5)
    _, outer, uv = _sample(pixels, fit, sma * 1.1, nclip, 2.5)
    assert len(inner) == fit["ndata"]
    if nclip:
        assert fit["nflag"] > 0
    weights = _weights(np.hstack([xy, uv]), pixels.shape[1])
    left = _mean_noise(inner, weights[: len(inner)])
    right = _mean_noise(outer, weights[len(inner) :])
    if sma < 11:
        assert left @ right > 0
    else:
        assert left @ right == 0
    np.testing.assert_allclose(fit["rms"], inner.std(ddof=1), rtol=1e-10)
    np.testing.assert_allclose(fit["int_err"], np.linalg.norm(left), rtol=1e-10)
    gradient_err = np.linalg.norm(right - left) / (0.1 * sma)
    np.testing.assert_allclose(fit["grad_error"], gradient_err, rtol=1e-10)
    np.testing.assert_allclose(fit["grad_r_error"], gradient_err / abs(fit["grad"]), rtol=1e-10)


def test_indistinguishable_weights_do_not_constrain_pixel_variance(native, pixels):
    fit = _fit(native, pixels, sma=1e-8, fix_center=True, fix_eps=True, fix_pa=True)
    assert fit["ndata"] > 9 and fit["rms"] > 0
    assert np.isnan(fit["int_err"]) and np.isnan(fit["grad_error"])
    assert all(np.isnan(fit[name]) for name in HARMONICS)


def test_retry_a_noisy_shallow_gradient_at_twice_the_distance():
    from native_helpers import require_native

    from pynbodyext.imaging.image import ImageData

    require_native()
    y, x = np.indices((101, 101)) - 50
    r = np.hypot(x, y)
    # A small bump on the first gradient ring and a displaced initial centre.
    pixels = 100 - r + np.exp(-0.5 * ((r - 11) / 0.5) ** 2)
    pixels += 4 * np.random.default_rng(42).normal(size=x.shape)
    image = ImageData(pixels)
    ring = image.fit_isophotes(10, eps=0, fix_eps=True, x0=58.5, y0=50.5, minit=1, maxit=2, conver=1.0)[0]
    assert ring.stop_code == 0
    # scipy.ndimage centres its first pixel at zero.
    geometry = {"x0": ring.x0 - 0.5, "y0": ring.y0 - 0.5, "pa": ring.pa, "eps": 0.0}
    _, inner, xy = _sample(pixels, geometry, 10)
    _, outer, uv = _sample(pixels, geometry, 12)
    np.testing.assert_allclose(ring.grad, (outer.mean() - inner.mean()) / 2)
    weights = _weights(np.hstack([xy, uv]), pixels.shape[1])
    left = _mean_noise(inner, weights[: len(inner)])
    right = _mean_noise(outer, weights[len(inner) :])
    np.testing.assert_allclose(ring.gradient_err, np.linalg.norm(right - left) / 2)


def test_fixed_and_unconstrained_parameters_have_no_formal_error(native, pixels):
    partial = _fit(native, pixels, fix_center=True, fix_eps=True)
    assert partial["stop_code"] == 0 and partial["pa_err"] > 0
    assert all(np.isnan(partial[name]) for name in GEOMETRY[:-1])
    fixed = _fit(native, pixels, fix_center=True, fix_eps=True, fix_pa=True)
    assert fixed["stop_code"] == 4 and all(np.isnan(fixed[name]) for name in GEOMETRY)
    assert all(np.isfinite(fixed[name]) and fixed[name] > 0 for name in HARMONICS)
    circular = _fit(native, pixels, fix_eps=True, eps=0.0)
    assert circular["stop_code"] == 0 and np.isnan(circular["pa_err"])
    assert circular["x0_err"] > 0


def test_failed_fits_do_not_report_fit_uncertainties(native, pixels):
    limited = _fit(native, pixels, eps=0.1, maxit=1)
    assert limited["stop_code"] == 2
    assert all(np.isnan(limited[name]) for name in GEOMETRY + HARMONICS)
    flat = _fit(native, np.ones_like(pixels))
    assert flat["stop_code"] == 5
    assert all(np.isnan(flat[name]) for name in (*GEOMETRY, *HARMONICS, "grad_r_error"))


def test_sequential_harmonics_require_enough_residual_degrees_of_freedom(native, pixels):
    pixels[:, 68:] = np.nan
    fit = _fit(native, pixels, sma=2, eps=0, pa=0, fix_center=True, fix_pa=True, fix_eps=True, fflag=0.2)
    assert fit["ndata"] == 8 and fit["stop_code"] == 4
    assert np.isfinite(fit["a3_err"]) and np.isfinite(fit["b3_err"])
    assert np.isnan(fit["a4_err"]) and np.isnan(fit["b4_err"])


@pytest.mark.parametrize("scale", [1e-180, 1e180])
def test_relative_and_projected_errors_preserve_intensity_scale(native, pixels, scale):
    reference = _fit(native, pixels)
    scaled = _fit(native, pixels * scale)
    for key in ("int_err", "grad_error"):
        np.testing.assert_allclose(scaled[key] / scale, reference[key], rtol=1e-9, err_msg=key)
    for key in (*GEOMETRY, *HARMONICS, "grad_r_error"):
        np.testing.assert_allclose(scaled[key], reference[key], rtol=1e-9, err_msg=key)
