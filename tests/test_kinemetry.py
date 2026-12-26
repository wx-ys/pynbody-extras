"""Independent velocity fields, ring geometry and masked harmonic measurements."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray
from scipy.interpolate import RegularGridInterpolator

from pynbodyext.imaging.image import ImageData


def disc(x, y, *, pa=37.2, q=0.62, velocity=180.0, offset=21.0):
    c, s = np.cos(np.radians(pa)), np.sin(np.radians(pa))
    u = x * c + y * s
    v = (y * c - x * s) / q
    return offset + velocity * u / np.sqrt(4**2 + u**2 + v**2)


@pytest.mark.parametrize("pa", [0.3, 37.2, 91.8, 179.9, 221.5, 359.8])
def test_free_ellipses_recover_receding_axis_and_rotation(pa):
    require_native()
    y, x = np.indices((181, 241)) - np.array([90, 120])[:, None, None]
    data = disc(x, y, pa=pa)
    data.flags.writeable = False
    fit = ImageData(data).kinemetry([18, 33, 51, 75])
    assert fit.valid.all()
    np.testing.assert_allclose(fit.pa_deg, pa, atol=0.02)
    np.testing.assert_allclose(fit.q, 0.62, atol=0.002)
    np.testing.assert_allclose(fit.k1, 180 * fit.sma / np.hypot(fit.sma, 4), rtol=0.001)
    np.testing.assert_allclose(fit.a0, 21, atol=1e-8)
    assert max(fit.k5_over_k1) < 0.0003
    assert np.all(fit.coverage == 1)
    np.testing.assert_array_equal(data, disc(x, y, pa=pa))


def test_twisted_nested_ellipses_across_the_angle_seam_and_counter_rotation():
    require_native()
    y, x = np.indices((261, 281)) - np.array([130, 140])[:, None, None]
    lo = np.hypot(x, y)
    hi = 2 * lo
    # Construct a smooth nested family independently from the fit.
    for _ in range(40):
        a = (lo + hi) / 2
        fraction = np.minimum(1, a / 120)
        pa = np.radians(350 + 32 * fraction)
        q = 0.82 - 0.19 * fraction
        u, v = x * np.cos(pa) + y * np.sin(pa), y * np.cos(pa) - x * np.sin(pa)
        outside = np.hypot(u, v / q) > a
        lo, hi = np.where(outside, a, lo), np.where(outside, hi, a)
    velocity = 150 * u / np.hypot(a, 5)
    radii = np.arange(20, 111, 10)
    fit = ImageData(velocity).kinemetry(radii)
    assert fit.valid.all()
    np.testing.assert_allclose(fit.q, 0.82 - 0.19 * radii / 120, atol=0.002)
    np.testing.assert_allclose(np.unwrap(fit.pa_deg, period=360), 350 + 32 * radii / 120, atol=0.03)
    # Opposite velocities on the same major axis must stay distinguishable.
    reverse = ImageData(np.where(a < 55, -velocity, velocity)).kinemetry([20, 95])
    assert reverse.valid.all()
    np.testing.assert_allclose(reverse.pa_deg, [170 + 32 / 6, 350 + 32 * 95 / 120 - 360], atol=0.04)


def test_fixed_geometry_recovers_signed_fifth_order_and_systemic_level():
    require_native()
    y, x = np.indices((241, 241)) - 120
    angle = np.arctan2(y / 0.7, x)
    image = ImageData(
        1300
        - 200 * np.cos(angle)
        + 4 * np.sin(angle)
        + 3 * np.sin(3 * angle)
        - 2 * np.cos(3 * angle)
        + 6 * np.sin(5 * angle)
        + 8 * np.cos(5 * angle)
    )
    fit = image.kinemetry(90, pa_deg=0, q=0.7)
    assert fit.valid[0] and fit.stop_code[0] == 4
    np.testing.assert_allclose(
        [fit.a0, fit.a1, fit.b1, fit.a3, fit.b3, fit.a5, fit.b5],
        np.array([1300, 4, -200, 3, -2, 6, 8])[:, None],
        atol=0.01,
    )
    np.testing.assert_allclose(fit.pa_deg, 180)
    np.testing.assert_allclose(fit.axis_pa_deg, 0)
    np.testing.assert_allclose(fit.k5_over_k1, 10 / np.hypot(200, 4), atol=0.0001)
    np.testing.assert_allclose(fit.k5, 10, atol=0.01)


def test_nonuniform_physical_axes_and_independent_pa_q_constraints():
    require_native()
    xe = np.linspace(-12, 12, 242)
    xe *= 1 + 0.001 * xe**2
    ye = np.linspace(9, -9, 182)
    x, y = np.meshgrid((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2)
    image = ImageData(
        SimArray(disc((x - 0.4) * 10, (y + 0.3) * 10), "km s^-1"),
        extent=(xe[0], xe[-1], ye[0] * 1000, ye[-1] * 1000),
        x_edges=SimArray(xe, "kpc"),
        y_edges=SimArray(ye * 1000, "pc"),
    )
    for fixed in ({"q": 0.62}, {"pa_deg": 37.2}, {}):
        profile = image.kinemetry([2, 4, 6], x0=0.4, y0=-0.3, **fixed)
        assert profile.valid.all()
        np.testing.assert_allclose(profile.sma.in_units("pc"), [2000, 4000, 6000])
        np.testing.assert_allclose(profile.q, 0.62, atol=0.002)
        np.testing.assert_allclose(profile.pa_deg, 37.2, atol=0.02)
        np.testing.assert_allclose(
            profile.k1.in_units("m s^-1"), 180000 / np.hypot(1, 0.4 / np.array([2, 4, 6])), rtol=8e-4
        )
        np.testing.assert_allclose(profile[0].y0.in_units("pc"), -300)
        assert not profile.k1.flags.writeable
    np.testing.assert_array_equal(image.post.kinemetry(sma=[2, 4, 6], x0=0.4, y0=-0.3).pa_deg, profile.pa_deg)


def test_masks_and_errors_agree_with_independent_weighted_design_and_pixel_covariance():
    require_native()
    y, x = np.indices((45, 53)) - np.array([22, 26])[:, None, None]
    velocity = disc(x, y, pa=0) + np.random.default_rng(71).normal(size=x.shape)
    good = ~((x > 4) & (y > 3))
    velocity[22, 9] = np.nan
    error = 1.3 + 0.04 * x + 0.01 * y
    error[12, 26] = 0
    fit = ImageData(velocity).kinemetry(17, q=0.71, pa_deg=0, n_samples=128, mask=good, error=error)
    theta = np.arange(128) * (2 * np.pi / 128)
    u, v = 17 * np.cos(theta), 0.71 * 17 * np.sin(theta)
    usable = np.where(good & (error > 0), velocity, np.nan)
    sampled = RegularGridInterpolator((y[:, 0], x[0]), usable)(np.c_[v, u])
    keep = np.isfinite(sampled)
    assert fit.valid[0] and fit.ndata[0] == keep.sum() < 128
    assert fit.coverage[0] == pytest.approx(keep.mean())
    design = np.column_stack([np.ones(128), *(f(j * theta) for j in (1, 3, 5) for f in (np.sin, np.cos))])[keep]
    # Project independent detector errors into correlated ring samples.
    ix, iy = np.floor(u[keep]).astype(int), np.floor(v[keep]).astype(int)
    weights = np.zeros((len(ix), velocity.size))
    for dx in (0, 1):
        for dy in (0, 1):
            idx = (iy + 22 + dy, ix + 26 + dx)
            h = (1 - np.abs(u[keep] - ix - dx)) * (1 - np.abs(v[keep] - iy - dy))
            weights[np.arange(len(ix)), np.ravel_multi_index(idx, velocity.shape)] = h * error[idx]
    sigma = np.linalg.norm(weights, axis=1)
    estimator = np.linalg.pinv(design / sigma[:, None]) / sigma
    coeff = estimator @ sampled[keep]
    np.testing.assert_allclose([fit[0][key] for key in ("a0", "a1", "b1", "a3", "b3", "a5", "b5")], coeff, atol=2e-11)
    noise = estimator @ weights
    dk1 = coeff[1:3] @ noise[1:3] / np.linalg.norm(coeff[1:3])
    dk5 = coeff[-2:] @ noise[-2:] / np.linalg.norm(coeff[-2:])
    np.testing.assert_allclose(fit.k1_err, np.linalg.norm(dk1), rtol=1e-10)
    np.testing.assert_allclose(fit.k5_err, np.linalg.norm(dk5), rtol=1e-10)
    np.testing.assert_allclose(
        fit.k5_over_k1_err, np.linalg.norm(dk5 - fit.k5_over_k1[0] * dk1) / fit.k1[0], rtol=1e-10
    )


def test_diagnostics_do_not_silently_treat_missing_or_unconstrained_rings_as_rotation():
    require_native()
    y, x = np.indices((91, 111)) - np.array([45, 55])[:, None, None]
    image = ImageData(disc(x, y))
    partial = image.kinemetry([12, 23, 34, 200], mask=(np.hypot(x, y) < 15) | (np.hypot(x, y) > 26), q=0.9)
    np.testing.assert_array_equal(partial.valid, [True, False, True, False])
    assert np.isnan(partial.k1[1]) and partial.ndata[-1] == 0 and partial.stop_code[-1] == 1
    rigid = ImageData(1.5 * x + 0.9 * y + 1e3).kinemetry(30)
    assert np.isnan(rigid.q[0]) and not rigid.valid[0]
    np.testing.assert_allclose(rigid.pa_deg, np.degrees(np.arctan2(0.9, 1.5)), atol=1e-4)
    np.testing.assert_allclose(rigid.k1, 30 * np.hypot(1.5, 0.9), rtol=1e-7)
    flat = ImageData(np.full_like(x, 10.0)).kinemetry(20)
    assert not flat.valid[0] and np.isnan(flat.pa_deg[0]) and np.isnan(flat.q[0])
    assert np.isnan(flat.k5_over_k1[0]) and flat.k1[0] == 0
    weak = image.kinemetry(12, min_k1=200)
    assert not weak.valid[0] and np.isnan(weak.k5_over_k1[0]) and 0 < weak.k1[0] < 200


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sma": []},
        {"sma": [1, 1]},
        {"sma": [5, 2]},
        {"sma": np.inf},
        {"sma": [-1]},
        {"sma": np.ma.array([2, 3], mask=[False, True])},
        {"q": 0},
        {"q": 1.2},
        {"pa_deg": np.nan},
        {"x0": -10},
        {"q_bounds": (0, 1)},
        {"q_bounds": (0.7, 0.2)},
        {"min_coverage": 1.1},
        {"min_k1": -1},
        {"n_samples": 10},
        {"n_samples": 14.5},
        {"n_samples": True},
        {"mask": np.ones((41, 51))},
        {"error": np.ones((51, 40))},
    ],
)
def test_input_contract(kwargs):
    require_native()
    with pytest.raises(ValueError):
        ImageData(np.zeros((51, 41))).kinemetry(**kwargs)


def test_missing_native_extension_is_local_to_kinemetry(monkeypatch):
    from pynbodyext.util import deps

    monkeypatch.setattr(deps, "_native_symbol", lambda name: None)
    image = ImageData(np.ones((40, 40)))
    with pytest.raises(ImportError, match="kinemetry"):
        image.kinemetry([2, 4])
    assert image.isophote(1)["area"] == 1600
