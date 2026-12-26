"""Recovery and failure modes for native elliptical isophote fitting."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.imaging.image import ImageData


def gaussian(x, y, *, x0=72.3, y0=53.7, eps=0.36, pa=0.61, sigma=22):
    c, s = np.cos(pa), np.sin(pa)
    u, v = x - x0, y - y0
    r2 = (c * u + s * v) ** 2 + ((c * v - s * u) / (1 - eps)) ** 2
    return 120 * np.exp(-0.5 * r2 / sigma**2)


def detector(**geometry):
    y, x = np.indices((110, 144)) + 0.5
    return gaussian(x, y, **geometry)


def test_rotated_profile_from_offset_seed():
    require_native()
    pixels = detector()
    original = pixels.copy()
    fit = ImageData(pixels).fit_isophotes([10, 16, 23, 37, 47], sma0=23, pa=0.3)
    np.testing.assert_array_equal(pixels, original)
    np.testing.assert_array_equal(fit["stop_code"], 0)
    assert fit["valid"].all()
    np.testing.assert_allclose(fit["sma"], [10, 16, 23, 37, 47])
    np.testing.assert_allclose(fit["x0"], 72.3, atol=0.01)
    np.testing.assert_allclose(fit["y0"], 53.7, atol=0.01)
    np.testing.assert_allclose(fit["eps"], 0.36, atol=0.001)
    np.testing.assert_allclose(fit["pa"], 0.61, atol=0.001)
    np.testing.assert_allclose(fit["intens"], 120 * np.exp(-0.5 * (fit["sma"] / 22) ** 2), rtol=0.001)
    assert np.all(fit["grad"] < 0)
    assert np.all(fit["ndata"] > 40)
    for name in ("a3", "b3", "a4", "b4"):
        np.testing.assert_allclose(fit[name], 0, atol=0.001)


def test_physical_nonuniform_axes_and_units():
    require_native()
    x = np.linspace(-10, 10, 202)
    y = np.linspace(-8, 8, 131)
    x = x * (1 + 0.001 * x**2)
    u, v = np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2)
    pixels = gaussian(u, v, x0=0.25, y0=-0.3, sigma=3)
    image = ImageData(SimArray(pixels, "Msol"), x_edges=SimArray(x, "kpc"), y_edges=SimArray(y * 1000, "pc"))
    fit = image.fit_isophotes([2, 4, 6], sma0=4, pa=0.5)
    assert fit["valid"].all()
    np.testing.assert_allclose(fit["sma"].in_units("pc"), [2000, 4000, 6000])
    np.testing.assert_allclose(fit["x0"].in_units("pc"), 250, atol=2)
    np.testing.assert_allclose(fit["y0"].in_units("pc"), -300, atol=2)
    np.testing.assert_allclose(fit["eps"], 0.36, atol=0.001)
    np.testing.assert_allclose(fit["pa"], 0.61, atol=0.001)
    np.testing.assert_allclose(
        fit["intens"].in_units("Msol"), 120 * np.exp(-(np.array([2, 4, 6]) ** 2) / 18), rtol=0.001
    )
    assert fit["grad"].units == fit["intens"].units / fit["sma"].units


def test_failures_are_retained_and_distinguished_from_fixed_geometry():
    require_native()
    image = ImageData(np.full((80, 100), 3.0))
    out = image.fit_isophotes([15, 100])
    assert not out["valid"].any()
    assert out["stop_code"][0] == 5
    assert out["ndata"][1] == 0 and np.isnan(out["intens"][1])
    fixed = image.fit_isophotes(15, fix_center=True, fix_eps=True, fix_pa=True)
    assert fixed["valid"][0] and fixed["stop_code"][0] == 4
    np.testing.assert_allclose(fixed["intens"], 3)
    assert np.isnan(fixed["b4"][0])
    limited = ImageData(detector()).fit_isophotes(20, minit=1, maxit=1)
    assert limited["stop_code"][0] == 2 and not limited["valid"][0]


@pytest.mark.parametrize("pa", [0.4, 1.56])
def test_flattened_disc_from_default_start(pa):
    require_native()
    y, x = np.indices((161, 181)) + 0.5
    x -= 90.8
    y -= 80.3
    c, s = np.cos(pa), np.sin(pa)
    r = np.hypot(c * x + s * y, (c * y - s * x) / 0.35)
    out = ImageData(np.exp(-r / 20)).fit_isophotes([20, 30, 40])
    assert out["valid"].all()
    np.testing.assert_allclose(out["pa"], pa, atol=0.002)
    np.testing.assert_allclose(out["eps"], 0.65, atol=0.002)


def test_linear_geometric_grids_and_circular_seed():
    require_native()
    image = ImageData(detector())
    profile = image.fit_isophotes(sma0=20, minsma=10, maxsma=40, step=1, eps=0)
    assert profile["valid"].all()
    np.testing.assert_allclose(profile["sma"], [10, 20, 40])
    np.testing.assert_allclose(profile["pa"], 0.61, atol=0.002)
    linear = image.fit_isophotes(sma0=20, minsma=10, maxsma=40, step=5, linear=True, fix_pa=True, pa=0.61)
    np.testing.assert_array_equal(linear["sma"], np.arange(10, 41, 5))
    np.testing.assert_array_equal(linear["pa"], 0.61)
    assert linear["valid"].all()


def test_clipping_bad_pixels_and_missing_arcs():
    require_native()
    pixels = detector(eps=0, x0=72.5, y0=55.5)
    pixels[55, 102] = 1e6
    pixels[55, 42] = np.nan
    image = ImageData(pixels)
    params = {"sma": 30, "x0": 72.5, "y0": 55.5, "eps": 0, "fix_pa": True, "fix_center": True, "fix_eps": True}
    raw = image.fit_isophotes(**params)
    clipped = image.fit_isophotes(**params, nclip=2)
    assert raw["intens"][0] > 1000
    assert clipped["nflag"][0] > raw["nflag"][0] > 0
    np.testing.assert_allclose(clipped["intens"], 120 * np.exp(-0.5 * (30 / 22) ** 2), rtol=0.001)
    partial = image.fit_isophotes(**params, mask=np.indices(pixels.shape)[1] < 72)
    assert not partial["valid"][0] and partial["stop_code"][0] == 1


def test_residual_harmonics_use_sine_cosine_and_absolute_gradient():
    require_native()
    y, x = np.indices((241, 241)) - 120
    phi = np.arctan2(y, x)
    # Known linear slope -2 and independent radial perturbations.
    r = np.hypot(x, y)
    image = ImageData(300 - 2 * r + 3.2 * np.sin(3 * phi) - 1.6 * np.cos(4 * phi))
    out = image.fit_isophotes(80, eps=0, fix_center=True, fix_eps=True, fix_pa=True)
    np.testing.assert_allclose(out["grad"], -2, atol=0.003)
    np.testing.assert_allclose(out["a3"], 0.02, atol=1e-4)
    np.testing.assert_allclose(out["b4"], -0.01, atol=1e-4)
    np.testing.assert_allclose([out["b3"], out["a4"]], 0, atol=1e-4)


@pytest.mark.parametrize(
    "settings",
    [
        {"sma": []},
        {"sma": [4, 0]},
        {"sma": [5, 5]},
        {"sma": np.nan},
        {"sma": [-1]},
        {"sma": [1, 2], "sma0": 4},
        {"sma": 5, "maxsma": 8},
        {"sma0": 20, "maxsma": 18},
        {"step": 0},
        {"step": 1e-12},
        {"maxit": 0},
        {"eps": 1},
        {"pa": np.inf},
        {"nclip": 1.5},
        {"sclip": 0},
        {"fflag": 1.1},
        {"conver": 0},
        {"x0": -4},
        {"fix_pa": "no"},
        {"mask": np.ones((144, 110))},
    ],
)
def test_reject_invalid_requests(settings):
    require_native()
    with pytest.raises(ValueError):
        ImageData(detector()).fit_isophotes(**settings)


def test_missing_extension_is_local_to_fit(monkeypatch):
    from pynbodyext.util import deps

    monkeypatch.setattr(deps, "_native_symbol", lambda name: None)
    image = ImageData(detector())
    with pytest.raises(ImportError, match="fit_isophotes"):
        image.fit_isophotes(12)
    assert image.isophote(10)["area"] > 0


def test_odd_harmonics_follow_the_reported_major_axis_across_zero():
    require_native()
    y, x = np.indices((251, 251)) - 125
    c, s = np.cos(-0.05), np.sin(-0.05)
    u, v = c * x + s * y, c * y - s * x
    r = np.hypot(u, v / 0.7)
    phi = np.arctan2(v, u)
    image = ImageData(300 - 2 * r + 3.2 * np.sin(3 * phi) + 2 * np.cos(3 * phi))
    out = image.fit_isophotes(80, eps=0.3, fix_eps=True, fix_center=True, pa=0)
    assert out["valid"][0]
    np.testing.assert_allclose(out["pa"], np.pi - 0.05, atol=0.001)
    np.testing.assert_allclose(out["a3"], -0.02, atol=0.0004)
    np.testing.assert_allclose(out["b3"], -0.0125, atol=0.0004)


@pytest.mark.parametrize("scale", [1e-180, 1e180])
def test_changes_of_intensity_scale_do_not_destroy_convergence(scale):
    require_native()
    fit = ImageData(detector() * scale).fit_isophotes(23, pa=0.3)
    assert fit["valid"][0]
    np.testing.assert_allclose(fit["eps"], 0.36, atol=0.001)
    assert np.isfinite(fit["rms"][0]) and fit["rms"][0] > 0


def test_nested_ellipses_recover_a_radial_twist_and_changing_flattening():
    require_native()
    y, x = np.indices((257, 321)) - np.array([128, 160])[:, None, None]
    # Bisect the nested ellipses. Freeze the outer geometry beyond the
    # furthest gradient ring so that the contours never cross in the corners.
    lower = np.hypot(x, y)
    upper = 2 * lower
    for _ in range(32):
        a = (lower + upper) / 2
        t = np.minimum(a, 135) / 110
        eps = 0.19 + 0.21 * t
        theta = 0.4 + 0.65 * t
        c, s = np.cos(theta), np.sin(theta)
        outside = np.hypot(c * x + s * y, (c * y - s * x) / (1 - eps)) > a
        lower, upper = np.where(outside, a, lower), np.where(outside, upper, a)
    radii = np.arange(10, 111, 5)
    profile = ImageData(100 * np.exp(-a / 44)).fit_isophotes(radii, sma0=40, pa=0.45)
    assert profile["valid"].all()
    np.testing.assert_allclose(profile["eps"], 0.19 + 0.21 * radii / 110, atol=0.001)
    np.testing.assert_allclose(profile["pa"], 0.4 + 0.65 * radii / 110, atol=0.001)
    np.testing.assert_allclose(profile["intens"], 100 * np.exp(-radii / 44), rtol=0.001)


def test_native_rejects_inconsistent_axes_and_unrepresentable_outer_ring():
    require_native()
    from pynbodyext import _native

    def fit(pixels, radii):
        axis = [-1e308, 0, 1e308]
        return _native.fit_isophotes(
            pixels, axis, axis, radii, 0, 1e308, 0.0, 0.0, 0.0, 0.0, False, False, False, 1, 10, 0.05, 0.7, 0, 3.0
        )

    with pytest.raises(ValueError, match="shape"):
        fit(np.ones((2, 3)), [1e307])
    with pytest.raises(ValueError, match="sma"):
        fit(np.ones((3, 3)), [1.7e308])


def test_compatible_cosmological_axes_and_strided_values():
    require_native()
    pixels = detector()
    image = ImageData(
        pixels[:, ::-1],
        extent=(144, 0, 0, 55),
        x_units="kpc a",
        y_units="kpc",
        units="Msol h^-1",
        conversion_context={"a": 0.5, "h": 0.7},
    )
    measured = image.fit_isophotes(25, pa=0.45)
    expected = ImageData(pixels).fit_isophotes(25, pa=0.45)
    assert measured["valid"][0]
    for column in ["x0", "y0", "sma"]:
        np.testing.assert_allclose(measured[column].in_units("kpc"), expected[column] * 0.5)
    np.testing.assert_allclose(measured["intens"].in_units("Msol"), expected["intens"] / 0.7)
    with pytest.raises(ValueError, match="Incompatible"):
        ImageData(pixels, x_units="kpc", y_units="K").fit_isophotes(25)
