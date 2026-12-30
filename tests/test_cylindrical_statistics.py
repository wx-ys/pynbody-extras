"""Conditional uncertainty for harmonic splines reuses the solver once per draw."""

import numpy as np
import pytest
from native_helpers import require_native
from test_adaptive_potential import grid, sphere, targets

from pynbodyext.analysis import potential
from pynbodyext.properties import fit_adaptive_potential, fit_cylindrical_potential


def test_grid_bootstrap_matches_independent_fits_and_preserves_phase(monkeypatch):
    require_native()
    x, m = sphere(65)
    m[::4] *= 3.0
    opts = grid(8, 3, 12)
    # Seeded fixed-total Poisson draws give an independent slow covariance check.
    rng = np.random.default_rng([73, 1])
    sample = []
    config = {k: v for k, v in opts.items() if k != "kind"}
    for _ in range(8):
        w = rng.poisson(1.0, len(x)) * m
        fit = fit_cylindrical_potential(x, w * (m.sum() / w.sum()), softening=0.35, threads=1, **config)
        sample.append(fit.components[0]["coefficients"])
    original = potential._particle_solver
    count = 0

    def made(*args, **kwargs):
        nonlocal count
        count += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(potential, "_particle_solver", made)
    kw = {"targets": targets(), "softening": 0.35, "seed": 73, "bootstrap": 8, "threads": 1, "protect": (2,)}
    model = fit_adaptive_potential(x, m, candidates=opts | {"shrinkage": 2.0}, **kw)
    q = model.quality
    assert count == 9
    assert q["search"]["bootstrap_gravity_samples"] == 8 * 9 * 9 * 12
    stats = q["source"]["all"]["statistics"]
    assert stats["draw_count"][0] == 8
    np.testing.assert_allclose(stats["variance"], np.var(sample, axis=0, ddof=1), rtol=1e-9, atol=1e-16)
    diff = sample - np.mean(sample, axis=0)
    cov = np.sum(diff[..., 1::2] * diff[..., 2::2], axis=0) / 7
    np.testing.assert_allclose(stats["cross"][..., 1::2], cov, rtol=1e-8, atol=1e-12)
    gain = stats["gain"]
    np.testing.assert_array_equal(gain[[0, 3, 4]], 1.0)
    assert 0 < gain[1] == gain[2] < 1 and 0 < gain[5] == gain[6] < 1
    table = model.components[0]["coefficients"]
    np.testing.assert_allclose(table, stats["raw"] * gain)
    # The derivatives must be from the very same filtered field.
    p = np.array([[0.13, 0.41, 0.05], [1.57, -0.3, 0.2]])
    phi = model.compile()
    h = 1e-5
    numerical = np.column_stack(
        [(np.asarray(phi(p - d)[0]) - np.asarray(phi(p + d)[0])) / (2 * h) for d in h * np.eye(3)]
    )
    np.testing.assert_allclose(numerical, model.acceleration(p), rtol=1e-6)
    raw = fit_adaptive_potential(x, m, candidates=opts, **kw)
    assert not np.array_equal(raw.components[0]["coefficients"], table)
    np.testing.assert_allclose(raw.coefficient_difference(model)[0], 0.0, atol=1e-12)
    count = 0
    shared = fit_adaptive_potential(
        x, m, candidates=[grid(4, 0, 6), grid(8, 2, 12), opts, opts | {"shrinkage": 2.0}], **kw
    )
    assert count == 9
    assert shared.quality["search"]["bootstrap_gravity_samples"] == 8 * 9 * 9 * 12
    assert shared.quality["source"]["all"]["noise_available"]


def test_grids_never_claim_a_filter_without_a_noise_estimate():
    require_native()
    x, m = sphere(60)
    with pytest.raises(ValueError, match="bootstrap"):
        fit_adaptive_potential(x, m, targets=targets(), softening=0.3, candidates=grid() | {"shrinkage": 1.0})


def test_grid_template_is_shared_across_openings_and_draws_with_one_query_per_axis_height(monkeypatch):
    require_native()
    from pynbodyext.kernels import _cylindrical

    x, m = sphere(200)
    settings = [grid(8, 2, 12, theta) for theta in (0.0, 0.3)]
    original = _cylindrical.grid_points
    calls = []

    def count(r, z, p):
        calls.append((len(r), len(z), p))
        return original(r, z, p)

    monkeypatch.setattr(_cylindrical, "grid_points", count)
    model = fit_adaptive_potential(x, m, targets=targets(), softening=0.3, bootstrap=4, seed=12, candidates=settings)
    usage = model.quality["search"]
    assert len(calls) == usage["grid_templates"] == 1
    assert usage["gravity_samples"] == 2 * 9 * 9 * 12
    assert usage["gravity_queries"] == 2 * 9 * (8 * 12 + 1)
    assert usage["bootstrap_gravity_queries"] == 4 * usage["gravity_queries"]
    selected = settings[model.quality["selected"]]
    fixed = fit_cylindrical_potential(
        x, m, softening=0.3, threads=1, **{k: v for k, v in selected.items() if k != "kind"}
    )
    np.testing.assert_allclose(model.components[0]["coefficients"], fixed.components[0]["coefficients"], rtol=1e-12)


def test_high_order_protection_includes_the_last_real_pair():
    from pynbodyext.kernels._mode_statistics import GridMoments
    from pynbodyext.kernels.expansion import protected_modes

    with pytest.raises(ValueError, match="protect"):
        protected_modes((129,))
    r = np.arange(4.0)
    draws = GridMoments((4, 4, 257))
    raw = np.ones((4, 4, 257))
    draws.add(2 * raw)
    draws.add(0.5 * raw)
    fitted, stats = draws.filtered(r, r - 1, raw, 1.0, protected_modes((128,)))
    np.testing.assert_array_equal(fitted[..., -2:], 1)
    assert np.all(stats["protected"][-2:])
    assert 0 < stats["gain"][-3] < 1
