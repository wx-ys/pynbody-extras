"""Estimate the mean intensity error when the ellipse can move at fixed radius."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.imaging.image import ImageData


def _disc():
    y, x = np.indices((101, 101), dtype=float) - 50
    c, s = np.cos(0.38), np.sin(0.38)
    radius = np.hypot(c * x + s * y, (c * y - s * x) / 0.65)
    return 100 * np.exp(-radius / 20) + np.random.default_rng(18).normal(0, 0.04, x.shape)


def test_refit_and_fixed_geometry_on_a_noisy_disc():
    require_native()
    image = ImageData(_disc())
    profile = image.fit_isophotes([18, 24, 31], sma0=24, eps=0.35, pa=0.38)
    assert np.all(profile.valid)
    np.testing.assert_allclose(profile.intens, 100 * np.exp(-profile.sma / 20), rtol=0.002)
    # Free ellipticity changes the mean radius even on a complete ellipse.
    assert np.all(profile.int_err_fit > profile.int_err)
    fixed = image.fit_isophotes(24, eps=0.35, pa=0.38, fix_center=True, fix_eps=True, fix_pa=True)[0]
    assert fixed.int_err_fit == fixed.int_err > 0
    failed = image.fit_isophotes(24, eps=0.1, minit=1, maxit=1)[0]
    assert not failed.valid and np.isnan(failed.int_err_fit)


def test_circular_refit_keeps_an_identifiable_centre():
    require_native()
    y, x = np.indices((101, 101)) - 50
    image = ImageData(np.exp(-np.hypot(x, y) / 20))
    free = image.fit_isophotes(24, eps=0.0)[0]
    assert free.valid and free.eps < 1e-8 and np.isnan(free.int_err_fit)
    locked = image.fit_isophotes(24, eps=0.0, fix_eps=True)[0]
    assert locked.valid and np.isfinite(locked.int_err_fit) and locked.int_err_fit > 0


def _dense_error(ring, pixels, sampling, free):
    x, y = ring.sampled_coordinates()
    # Separable interpolation weights give the full sample covariance for
    # independent unit-variance pixels, including overlapping stencils.
    wx = np.maximum(1 - abs(x[:, None] - 0.5 - np.arange(pixels.shape[1])), 0)
    wy = np.maximum(1 - abs(y[:, None] - 0.5 - np.arange(pixels.shape[0])), 0)
    covariance = (wx @ wx.T) * (wy @ wy.T)
    data = np.sum((wy @ pixels) * wx, axis=1)

    def axes(x0, y0, pa, eps):
        dx, dy = x - x0, y - y0
        c, s = np.cos(pa), np.sin(pa)
        return c * dx + s * dy, (c * dy - s * dx) / (1 - eps)

    geometry = np.array([ring.x0, ring.y0, ring.pa, ring.eps])
    u, v = axes(*geometry)
    angle = np.arctan2(v if sampling == "eccentric" else v * (1 - ring.eps), u)
    design = np.column_stack((np.ones_like(x), np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)))
    inverse = np.linalg.pinv(design)
    residual = np.eye(len(x)) - design @ inverse
    sigma = np.linalg.norm(residual @ data) / np.sqrt(np.sum(residual * covariance))

    # Numerically differentiate the elliptical radius at the observed
    # positions. Free centre coordinates form a pair in the harmonic fit.
    changes = np.eye(4)[free] * 1e-5
    derivatives = (
        np.column_stack([np.hypot(*axes(*(geometry + d))) - np.hypot(*axes(*(geometry - d))) for d in changes]) / 2e-5
    )
    modes = inverse[1:][free]
    response = np.eye(len(x)) - derivatives @ np.linalg.solve(modes @ derivatives, modes)
    mean = response.mean(axis=0)
    return sigma * np.sqrt(mean @ covariance @ mean)


@pytest.mark.parametrize("sampling", ["polar", "eccentric"])
@pytest.mark.parametrize("locks", [{}, {"fix_center": True}, {"fix_pa": True}, {"fix_eps": True}])
def test_refit_error_with_a_missing_arc_and_partial_locks(sampling, locks):
    require_native()
    pixels = _disc()
    mask = np.ones_like(pixels, dtype=bool)
    mask[45:58, 64:80] = False
    ring = ImageData(pixels).fit_isophotes(24, eps=0.35, pa=0.38, sampling=sampling, mask=mask, **locks)[0]
    assert ring.valid and ring.nflag > 0
    free = [name not in locks for name in ("fix_center", "fix_center", "fix_pa", "fix_eps")]
    expected = _dense_error(ring, pixels, sampling, free)
    np.testing.assert_allclose(ring.int_err_fit, expected, rtol=1e-8)
