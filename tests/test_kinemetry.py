"""Independent velocity fields, ring geometry and masked harmonic measurements."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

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
    np.testing.assert_allclose(fit.pa_offset_deg(0), -10 + 32 * radii / 120, atol=0.03)
    assert abs(reverse.pa_offset_deg(reverse.pa_deg[-1])[0]) > 155
    assert abs(reverse.pa_offset_deg(reverse.pa_deg[-1], directed=False)[0]) < 21


@pytest.mark.parametrize("q,start,twist,fifth", [(0.75, -18, 35, 11), (0.53, -2.4, 27, 9)])
def test_competing_ellipses_in_a_twisted_disc_with_a_counter_rotating_core(q, start, twist, fifth):
    """The smallest coarse-grid residual can lie in the wrong minimum in q."""
    require_native()
    y, x = np.indices((129, 129)) - 64
    lower = np.hypot(x, y)
    upper = 2 * lower
    for _ in range(45):
        r = (lower + upper) / 2
        pa = np.deg2rad(start + twist * np.minimum(r / 60, 1.0))
        u = x * np.cos(pa) + y * np.sin(pa)
        v = (y * np.cos(pa) - x * np.sin(pa)) / q
        outside = np.hypot(u, v) > r
        lower, upper = np.where(outside, r, lower), np.where(outside, upper, r)
    speed = 165 * np.tanh((r - 22) / 4) * u / np.hypot(r, 4)
    speed += fifth * np.exp(-(((r - 40) / 6) ** 2)) * np.cos(5 * np.arctan2(v, u))
    fit = ImageData(speed).kinemetry([18, 22, 24, 26, 32, 36, 40], min_k1=10)
    np.testing.assert_array_equal(fit.stop_code, [0, 6, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(fit.q[fit.valid], q, atol=0.005)
    expected = start + twist * fit.sma / 60 + 180 * (fit.sma < 22)
    delta = (fit.pa_deg - expected + 180) % 360 - 180
    np.testing.assert_allclose(delta[fit.valid], 0, atol=0.2)
    assert fit.k5[-1] == pytest.approx(fifth, abs=0.2)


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


@pytest.mark.parametrize("grouped", [False, True])
def test_masks_and_errors_agree_with_independent_weighted_design_and_pixel_covariance(grouped):
    require_native()
    y, x = np.indices((45, 53)) - np.array([22, 26])[:, None, None]
    velocity = disc(x, y, pa=0) + np.random.default_rng(71).normal(size=x.shape)
    good = ~((x > 4) & (y > 3))
    velocity[22, 9] = np.nan
    error = 1.3 + 0.04 * x + 0.01 * y
    error[12, 26] = 0
    labels = (x + 26) // 3 + 20 * ((y + 22) // 3) if grouped else np.arange(x.size).reshape(x.shape)
    if grouped:
        labels[x == -13] = -1
    options = {
        "q": 0.71,
        "pa_deg": 0,
        "n_samples": 128,
        "mask": good,
        "error": error,
        "error_bins": labels if grouped else None,
    }
    image = ImageData(velocity)
    fit = image.kinemetry(17, **options)
    theta = np.arange(128) * (2 * np.pi / 128)
    u, v = 17 * np.cos(theta), 0.71 * 17 * np.sin(theta)
    usable = np.where(good & (error > 0) & (labels >= 0), velocity, np.nan)
    sampled = RegularGridInterpolator((y[:, 0], x[0]), usable)(np.c_[v, u])
    keep = np.isfinite(sampled)
    if grouped:
        # The extra excluded stripe leaves 95 of 128 samples, one below
        # the default cut. Test both rejection and the conditional errors.
        assert keep.sum() == fit.ndata[0] == 95 and fit.stop_code[0] == 1
        assert not fit.valid[0] and np.isnan(fit.k1_err[0])
        fit = image.kinemetry(17, min_coverage=95 / 128, **options)
    assert fit.valid[0] and fit.ndata[0] == keep.sum() < 128
    assert fit.coverage[0] == pytest.approx(keep.mean())
    design = np.column_stack([np.ones(128), *(f(j * theta) for j in (1, 3, 5) for f in (np.sin, np.cos))])[keep]
    # Each column is one independent detector pixel or IFU bin.
    ix, iy = np.floor(u[keep]).astype(int), np.floor(v[keep]).astype(int)
    weights = np.zeros((len(ix), velocity.size))
    for dx in (0, 1):
        for dy in (0, 1):
            idx = (iy + 22 + dy, ix + 26 + dx)
            h = (1 - np.abs(u[keep] - ix - dx)) * (1 - np.abs(v[keep] - iy - dy))
            weights[np.arange(len(ix)), labels[idx]] += h * error[idx]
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


def test_axis_ratios_within_one_final_search_step_of_a_limit_are_flagged():
    require_native()
    y, x = np.indices((121, 141)) - np.array([60, 70])[:, None, None]
    image = ImageData(disc(x, y))
    ring = image.kinemetry(35)[0]
    assert ring.valid and not ring.q_at_bound
    for limits in ((ring.q - 1.3e-8, 1.0), (0.2, ring.q + 1.3e-8)):
        constrained = image.kinemetry(35, q_bounds=limits)[0]
        assert constrained.valid and constrained.q_at_bound
    assert not image.kinemetry(35, q=0.2)[0].q_at_bound


def test_diagnostics_do_not_silently_treat_missing_or_unconstrained_rings_as_rotation():
    require_native()
    y, x = np.indices((91, 111)) - np.array([45, 55])[:, None, None]
    image = ImageData(disc(x, y))
    partial = image.kinemetry([12, 23, 34, 200], mask=(np.hypot(x, y) < 15) | (np.hypot(x, y) > 26), q=0.9)
    np.testing.assert_array_equal(partial.valid, [True, False, True, False])
    assert partial.get_closest(200).sma == 200
    assert partial.get_closest(200, valid_only=True).sma == 34
    with pytest.raises(ValueError, match="No valid"):
        partial[~partial.valid].get_closest(200, valid_only=True)
    assert np.isnan(partial.k1[1]) and partial.ndata[-1] == 0 and partial.stop_code[-1] == 1
    assert np.isnan(partial.pa_offset_deg(0)[~partial.valid]).all()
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
        {"error_bins": np.zeros((51, 41), dtype=int)},
        {"error": np.ones((51, 41)), "error_bins": np.zeros((51, 40), dtype=int)},
        {"error": np.ones((51, 41)), "error_bins": np.zeros((51, 41), dtype=float)},
        {"error": np.ones((51, 41)), "error_bins": np.full((51, 41), -2)},
    ],
)
def test_input_contract(kwargs):
    require_native()
    with pytest.raises(ValueError):
        ImageData(np.zeros((51, 41))).kinemetry(**kwargs)


def test_measured_coverage_is_an_inclusive_threshold():
    require_native()
    y, x = np.indices((81, 81)) - 40
    image = ImageData(80 * x / np.sqrt(36 + x * x + 3 * y * y))
    options = {"q": 0.6, "pa_deg": 0, "mask": x < 3, "n_samples": 38}
    # (21 / 38) * 38 rounds above 21, even though this is the exact reported fraction.
    coverage = 21 / 38
    ring = image.kinemetry(20, min_coverage=coverage, **options)[0]
    assert ring.ndata == 21 and ring.coverage == coverage and ring.valid
    assert image.kinemetry(20, min_coverage=np.nextafter(coverage, 1), **options)[0].stop_code == 1


def test_a_narrow_detector_does_not_break_the_solid_body_degeneracy():
    require_native()
    y, x = np.indices((21, 85)) - np.array([10, 42])[:, None, None]
    image = ImageData(3 * x + 65)
    free = image.kinemetry([20, 25, 30])
    np.testing.assert_array_equal(free.stop_code, [5, 5, 5])
    np.testing.assert_allclose(free.pa_deg, 0, atol=0.001)
    assert np.isnan(free.q).all()
    fixed = image.kinemetry([20, 25, 30], q=0.3)
    assert fixed.valid.all()
    np.testing.assert_allclose(fixed.k1, [60, 75, 90])


def test_coverage_cut_must_not_push_the_fitted_ellipse_out_of_a_mask():
    require_native()
    y, x = np.indices((101, 101)) - 50
    im = ImageData(disc(x, y, q=0.38, pa=0))
    keep = (np.abs(x) >= 13) | (np.abs(y) >= 12)
    low = im.kinemetry([24, 35, 45], mask=keep, min_coverage=0.5)
    high = im.kinemetry([24, 35, 45], mask=keep, min_coverage=1)
    assert low.valid.all() and 0.5 < low.coverage[0] < 0.75
    np.testing.assert_allclose(low.q, 0.38, atol=0.002)
    np.testing.assert_array_equal(high.stop_code, [1, 0, 0])
    np.testing.assert_array_equal(high.coverage, low.coverage)
    np.testing.assert_array_equal(high.q[1:], low.q[1:])
    assert np.isnan(high.q[0]) and np.isnan(high.k1[0])


def test_central_components_with_different_angular_gradients():
    """At small radii q changes the objective much more slowly than PA."""
    require_native()
    y, x = np.indices((61, 61)) - 30
    c, s = np.cos(0.071), np.sin(0.071)
    u, v = c * x + s * y, c * y - s * x
    image = 150 * u / np.sqrt(121 + u**2 + (v / 0.55) ** 2)
    image += 25 * x / np.sqrt(100 + x**2 + ((y + x) / 0.73) ** 2)
    interpolate = RegularGridInterpolator((y[:, 0], x[0]), image)
    psi = np.arange(32) * 2 * np.pi / 32
    basis = np.stack([np.ones_like(psi), np.sin(psi), np.cos(psi), np.sin(3 * psi), np.cos(3 * psi)], axis=1)

    def terms(geometry):
        pa, q = geometry
        dx, dy = 2 * np.cos(psi), 2 * q * np.sin(psi)
        values = interpolate((dx * np.sin(pa) + dy * np.cos(pa), dx * np.cos(pa) - dy * np.sin(pa)))
        return np.linalg.lstsq(basis, values, rcond=None)[0][[1, 3, 4]]

    ref = least_squares(terms, [0.05, 0.65], bounds=([-np.inf, 0.2], [np.inf, 1]), ftol=1e-12)
    ring = ImageData(image).kinemetry([2])[0]
    assert ring.valid
    np.testing.assert_allclose([np.deg2rad(ring.pa_deg), ring.q], ref.x, atol=1e-5)
    np.testing.assert_allclose([ring.a1, ring.a3, ring.b3], ref.fun, atol=1e-5)


def test_missing_native_extension_is_local_to_kinemetry(monkeypatch):
    from pynbodyext.util import deps

    monkeypatch.setattr(deps, "_native_symbol", lambda name: None)
    image = ImageData(np.ones((40, 40)))
    with pytest.raises(ImportError, match="kinemetry"):
        image.kinemetry([2, 4])
    assert image.isophote(1)["area"] == 1600
