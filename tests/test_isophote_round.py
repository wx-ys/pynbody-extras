"""Near a circle the identifiable coordinates are eps*cos(2*pa) and eps*sin(2*pa)."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.imaging.image import ImageData


def disc(eps, pa, profile):
    y, x = np.indices((201, 201), dtype=float) - 100
    c, s = np.cos(pa), np.sin(pa)
    radius = np.hypot(c * x + s * y, (c * y - s * x) / (1 - eps))
    if profile == "exponential":
        return ImageData(np.exp(-radius / 20))
    if profile == "gaussian":
        return ImageData(np.exp(-0.5 * (radius / 25) ** 2))
    return ImageData(180 - radius)


@pytest.mark.parametrize("profile", ["linear", "exponential", "gaussian"])
@pytest.mark.parametrize("eps", [0.0, 0.0001, 0.001, 0.00999, 0.01001, 0.03])
def test_subpixel_flattening_recovers_shape_across_a_sweep(eps, profile):
    require_native()
    pa = 1.13
    fit = disc(eps, pa, profile).fit_isophotes(np.arange(10, 81, 5), sma0=30.0)
    np.testing.assert_array_equal(fit.stop_code, 0)
    # The PA alone is not an observable on an exact circle.
    np.testing.assert_allclose(fit.eps * np.exp(2j * fit.pa), eps * np.exp(2j * pa), atol=3e-4)
    np.testing.assert_allclose(fit.x0, 100.5, atol=0.004)
    np.testing.assert_allclose(fit.y0, 100.5, atol=0.004)


@pytest.mark.parametrize("pa", [0.0, 0.7, 1.56, 3.14])
def test_free_shape_at_zero_and_small_seeds_is_well_conditioned(pa):
    require_native()
    eps = 0.002
    image = disc(eps, pa, "exponential")
    for initial in (0.0, 1.0e-14, 0.01):
        ring = image.fit_isophotes(40, eps=initial, pa=2.12, fix_center=True)[0]
        assert ring.stop_code == 0 and ring.valid
        assert abs(ring.eps * np.exp(2j * ring.pa) - eps * np.exp(2j * pa)) < 3e-5


def test_prescribed_round_geometry_and_failed_iterations():
    require_native()
    image = disc(0.001, 0.86, "exponential")
    locked = image.fit_isophotes(30, eps=0.0, fix_eps=True, pa=0.79)[0]
    assert locked.eps == 0 and locked.pa == 0.79 and np.isnan(locked.pa_err)
    fixed_pa = image.fit_isophotes(30, eps=0.001, fix_pa=True, pa=0.86)[0]
    assert fixed_pa.pa == 0.86 and np.isnan(fixed_pa.pa_err)
    limited = image.fit_isophotes(30, eps=0.009, pa=0.0, minit=1, maxit=1)[0]
    assert not limited.valid and limited.stop_code == 2
