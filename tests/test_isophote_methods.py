"""Check solver choices, fixed boundaries and numerical recovery on known ellipses."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.imaging.image import ImageData


def elongated():
    y, x = np.indices((201, 213), dtype=float)
    c, s = np.cos(0.71), np.sin(0.71)
    x -= 107.2
    y -= 99.7
    return ImageData(120 * np.exp(-np.hypot(c * x + s * y, (c * y - s * x) / 0.33) / 35))


@pytest.mark.parametrize("sampling", ["polar", "eccentric"])
@pytest.mark.parametrize("method", ["auto", "classic", "simultaneous"])
def test_sampling_and_updates_have_consistent_geometry(sampling, method):
    require_native()
    fit = elongated().fit_isophotes([24, 32, 45, 59], sma0=32, eps=0.5, pa=0.58, method=method, sampling=sampling)
    np.testing.assert_array_equal(fit.stop_code, 0)
    np.testing.assert_allclose(fit.eps, 0.67, atol=0.001)
    np.testing.assert_allclose(fit.pa, 0.71, atol=0.0006)
    np.testing.assert_allclose(fit.x0, 107.7, atol=0.006)
    np.testing.assert_allclose(fit.y0, 100.2, atol=0.006)
    np.testing.assert_allclose(fit.intens, 120 * np.exp(-fit.sma / 35), rtol=0.002)
    assert np.all(np.isfinite(fit.int_err_fit))
    for row in fit:
        x, y = row.sampled_coordinates()
        c, s = np.cos(row.pa), np.sin(row.pa)
        dx, dy = x - row.x0, y - row.y0
        u, v = c * dx + s * dy, (c * dy - s * dx) / (1 - row.eps)
        np.testing.assert_allclose(np.hypot(u, v), row.sma)
        if sampling == "eccentric":
            np.testing.assert_allclose(np.diff(np.unwrap(np.arctan2(v, u))), 2 * np.pi / row.n_data)


@pytest.mark.parametrize("method", ["auto", "classic", "simultaneous"])
def test_fixed_orientation_projects_out_an_impossible_negative_flattening(method):
    require_native()
    y, x = np.indices((201, 201), dtype=float) - 100
    for radius, expected in [(np.hypot(x / 0.9, y), 0.0), (np.hypot(x, y / 0.9), 0.1)]:
        image = ImageData(np.exp(-radius / 20))
        row = image.fit_isophotes(30, eps=0.05, pa=0, fix_pa=True, x0=101, y0=100.5, method=method)[0]
        assert row.stop_code == 0 and row.pa == 0
        assert abs(row.eps - expected) < 0.001 and abs(row.x0 - 100.5) < 0.002
        if expected == 0:
            assert np.isnan(row.ellip_err)


@pytest.mark.parametrize("key,bad", [("method", "other"), ("sampling", "none"), ("method", None), ("sampling", False)])
def test_algorithm_choices_are_validated(key, bad):
    require_native()
    with pytest.raises(ValueError, match=key):
        elongated().fit_isophotes(32, **{key: bad})


def test_default_on_a_flattened_rotated_object_needs_no_starting_ellipse():
    require_native()
    fit = elongated().fit_isophotes()
    use = (fit.sma > 18) & (fit.sma < 65)
    assert fit.valid[use].all()
    np.testing.assert_allclose(fit.eps[use], 0.67, atol=0.002)
    np.testing.assert_allclose(fit.pa[use], 0.71, atol=0.002)


def test_saved_profiles_without_a_refit_error_keep_their_original_values():
    require_native()
    from pynbodyext.calculate.bins._visual_values import _isophotes

    image = ImageData(elongated().data, units="K")
    fit = image.fit_isophotes([25, 40], eps=0.65, pa=0.72)
    for value in (fit, fit[0]):
        data = value._isophote_payload()
        del data["columns"]["int_err_fit"]
        del data["method"], data["sampling"]
        restored = _isophotes(data)
        assert restored.method == "classic" and restored.sampling == "polar"
        np.testing.assert_array_equal(restored.int_err, value.int_err)
        assert np.isnan(restored.int_err_fit).all()
        assert restored.int_err_fit.units == value.int_err.units


def test_nearest_usable_ring_skips_failed_rows():
    require_native()
    fit = elongated().fit_isophotes([32, 200], sma0=32, eps=0.67, pa=0.71)
    assert fit.get_closest(200).sma == 200
    assert fit.get_closest(200, valid_only=True).sma == 32
    with pytest.raises(ValueError, match="No valid"):
        fit[1:].get_closest(200, valid_only=True)


def test_harmonic_basis_and_requested_method_survive_slicing_and_storage():
    require_native()
    from pynbodyext.calculate.store.codec import ValueCodec

    fit = elongated().fit_isophotes([30, 45], method="simultaneous", sampling="eccentric")
    codec = ValueCodec(portable_only=True)
    for item in (fit, fit[1:], fit[1]):
        restored = codec.decode(codec.encode(item))
        assert restored.method == "simultaneous" and restored.sampling == "eccentric"
        np.testing.assert_array_equal(restored.intensity_err_fit, item.int_err_fit)


def test_auto_uses_the_remaining_budget_on_a_noisy_disc():
    require_native()
    y, x = np.indices((101, 101)) - 50
    noise = np.random.default_rng(10).normal(0, 5, x.shape)
    image = ImageData(100 * np.exp(-np.hypot(x, y / 0.78) / 22) + noise)
    ring = image.fit_isophotes(30)[0]
    assert ring.stop_code == 0 and 25 < ring.n_iter <= 50
    assert abs(ring.eps - 0.22) < 0.04
    assert abs(ring.x0 - 50.5) < 1
    assert abs(np.sin(ring.pa)) < 0.05
    # The two policies share the initial single-term trajectory.
    for method in ("auto", "classic"):
        limited = image.fit_isophotes(30, method=method, minit=25, maxit=25)[0]
        assert limited.stop_code == 2 and limited.n_iter == 25
