"""Unit invariance, exact jumps and shared ordering of path distributions."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext import viz
from pynbodyext.imaging.volume import _distribution, transfer


@pytest.fixture(params=["reference", "native"])
def engine(request, monkeypatch):
    if request.param == "reference":
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    else:
        require_native()


@pytest.mark.parametrize("ramp", [False, True])
def test_scaled_half_weight_jump_is_left_inverse_even_at_neighboring_levels(engine, ramp):
    weights = np.repeat(np.arange(1, 1001) / 1000.0, 2)
    x = np.tile([0.0 if ramp else 1.0, 3.0], 1000)
    y = np.tile([1.0, 3.0], 1000)
    offsets = np.arange(0, len(x) + 1, 2, dtype=np.intp)
    levels = np.array([np.nextafter(50.0, 0.0), 50.0, np.nextafter(50.0, 100.0)])
    below, at, above = _distribution._percentiles((x, y, weights, weights, offsets), levels)
    np.testing.assert_allclose(below, 1.0, rtol=5e-16)
    np.testing.assert_array_equal(at, 1.0)
    np.testing.assert_array_equal(above, 3.0)


@pytest.mark.parametrize("level", [16.0, 84.0])
def test_exact_weight_ratio_when_the_total_rounds_up(engine, level):
    # 16 and 84 times this binary64 scale are exact. Their sum rounds up.
    w = np.array([level, 100.0 - level]) * 0.0237
    x = np.array([1.0, 3.0])
    levels = np.array([np.nextafter(level, 0.0), level, np.nextafter(level, 100.0)])
    actual = _distribution._percentiles((x, x, w, w, np.array([0, 2], dtype=np.intp)), levels)
    np.testing.assert_array_equal(actual[:, 0], [1.0, 1.0, 3.0])


@pytest.mark.parametrize("slope", [49, -49])
def test_endpoint_at_reconstructed_zero_crossing(engine, slope):
    # The rounded root leaves a spurious positive density if simply evaluated again.
    vol = viz.VoronoiVolume([[0, 0, 0]], v=[0.0], w=[1.0]).with_gradients(
        gradients={"v": [[0, 0, 1]], "w": [[0, 0, slope]]}, limit=False
    )
    cam = viz.Camera([0] * 3, [0, 0, 1], 1, 2, 1)
    obs = viz.view(cam).query("v.p0@w", "v.p100@w").apply(vol)
    assert obs.image("v.p0@w").data.item() == pytest.approx(-1 / slope if slope > 0 else -1)
    assert obs.image("v.p100@w").data.item() == pytest.approx(-1 / slope if slope < 0 else 1)


@pytest.mark.parametrize("backend", ["cartesian", "voronoi", "linear"])
def test_normalized_projections_survive_path_weight_overflow(engine, backend):
    cam = viz.Camera([0] * 3, [0, 0, 1], 1, 4, 1)
    if backend == "cartesian":
        vol = viz.grid(
            {"v": np.array([[[-1.0, 1.0]]]), "w": np.full((1, 1, 2), 1e308)}, edges=([-1, 1], [-1, 1], [-2, 0, 2])
        )
    else:
        vol = viz.VoronoiVolume([[0, 0, -1], [0, 0, 1]], v=[-1.0, 1.0], w=[1e308] * 2)
        if backend == "linear":
            vol = vol.with_gradients(gradients={"v": [[0, 0, 0]] * 2, "w": [[0, 0, 0]] * 2}, limit=False)
    expected = {"mean": 0, "disp": 1, "rms": 1, "skewness": 0, "p16": -1, "p84": 1}
    req = viz.view(cam).query(*(f"v.{k}@w" for k in expected))
    with np.errstate(over="raise", invalid="raise"):
        obs = viz.scene(vol).observe(req)
    for k, value in expected.items():
        np.testing.assert_allclose(obs.image(f"v.{k}@w").data, value, atol=2e-15)


def test_distinct_percentile_spellings_use_one_numeric_level(monkeypatch):
    original = _distribution._percentiles
    calls = []

    def record(pieces, levels):
        calls.append(levels.tolist())
        return original(pieces, levels)

    monkeypatch.setattr(_distribution, "_percentiles", record)
    x = np.array([1.0, 3.0])
    w = np.ones_like(x)
    keys = ["p50", "p050", "p16", "p50.0"]
    results = _distribution.distribution((x, x, w, w, np.array([0, 2], dtype=np.intp)), keys)
    assert list(results) == keys
    assert calls == [[50.0, 16.0]]
    for k in keys:
        np.testing.assert_array_equal(results[k], [1.0])


def test_negative_generator_weights_are_rejected_before_reconstruction():
    vol = viz.VoronoiVolume([[0, 0, -1], [0, 0, 1]], v=[1.0, 3.0], w=[2.0, -1.0])
    cam = viz.Camera([0] * 3, [0, 0, 1], 1, 4, 1)
    with pytest.raises(ValueError, match="nonnegative"):
        viz.view(cam).query("v.mean@w", "v.p50@w").apply(vol)


def test_physical_support_overflow_is_reported():
    vol = viz.VoronoiVolume([[0, 0, 0]], v=[1.0], w=[1e308])
    cam = viz.Camera([0] * 3, [0, 0, 1], 1, 4, 1)
    with pytest.raises(OverflowError, match="rescale"):
        viz.view(cam).weight_integral("v", weight="w").apply(vol)


@pytest.mark.parametrize("amplitude", [1e16, 1e308])
def test_shared_mean_of_exact_opposites_has_no_bulk_residual(amplitude):
    values = np.array([amplitude, -amplitude])
    weights = np.ones(2)
    pieces = values, values, weights, weights, np.array([0, 2], dtype=np.intp)
    maps = _distribution.distribution(pieces, ["mean", "rms", "std"])
    assert maps["mean"][0] == 0.0
    np.testing.assert_allclose(maps["std"], amplitude)


def test_finite_affine_weight_integral_survives_endpoint_sum_overflow(engine):
    mesh = viz.VoronoiVolume([[0, 0, 0]], v=[1.0], w=[1e308]).with_gradients(gradients={"w": [[0, 0, 0]]}, limit=False)
    cam = viz.Camera([0] * 3, [0, 0, 1], 1, 0.5, 1)
    with np.errstate(over="raise", invalid="raise"):
        obs = viz.view(cam).weight_integral("v", weight="w").apply(mesh)
    assert obs.image("v_weight_integral").data.item() == pytest.approx(5e307)


def test_shared_moment_batch_uses_one_reconstruction(monkeypatch):
    from pynbodyext.imaging.volume import _observation

    def unexpected(*args):
        pytest.fail("Moments should share the same piecewise distribution")

    monkeypatch.setattr(_observation, "_moments", unexpected)
    monkeypatch.setattr(_observation._Chords, "dispersion", unexpected)
    vol = viz.VoronoiVolume([[0, 0, 0]], v=[1.0], w=[1.0]).with_gradients(
        gradients={"v": [[0, 0, 1]], "w": [[0, 0, 1]]}, limit=False
    )
    cam = viz.Camera([0] * 3, [0, 0, 1], 1, 2, 1)
    # Both velocity and weight vary from 0 to 2 on a uniform chord.
    expected = {"mean": 4 / 3, "disp": np.sqrt(2) / 3, "variance": 2 / 9, "rms": np.sqrt(2)}
    obs = viz.view(cam).query(*(f"v.{k}@w" for k in expected)).apply(vol)
    for k, value in expected.items():
        np.testing.assert_allclose(obs.image(f"v.{k}@w").data, value, atol=2e-15)


@pytest.mark.parametrize("overlapping", [True, False])
def test_many_affine_levels_agree_with_scalar_queries_and_reference(overlapping):
    require_native()
    from pynbodyext import _native

    rng = np.random.default_rng(181)
    x = rng.normal(size=128)
    y = x + rng.normal(size=128) * (3.0 if overlapping else 0.01)
    y[::5] = x[::5]
    a, b = 10 ** rng.uniform(-6, 6, size=(2, len(x)))
    q = rng.permutation(np.linspace(0.0, 100.0, 65))
    args = (x, y, a, b, np.array([0, len(x)], dtype=np.intp))
    batched = _native.ray_percentiles(*args, q)[:, 0]
    scalar = [_native.ray_percentiles(*args, np.array([level]))[0, 0] for level in q]
    np.testing.assert_allclose(batched, scalar, atol=1e-13)
    np.testing.assert_allclose(batched, _distribution._cdf_inverse(x, y, a, b, q), atol=1e-13)
