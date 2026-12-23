"""Check affine Voronoi sampling and weighted path moments against NumPy."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.imaging.volume import Camera, TransferFunction, VoronoiVolume, gradients, transfer
from pynbodyext.util.voronoi import VoronoiIndex


def _record_native_calls(monkeypatch):
    native = transfer._volume_kernel
    calls = []

    def checked(name):
        if name not in ("gradient_moments", "gradient_sample", "volume_midpoints"):
            return native(name)

        def call(*args):
            result = native(name)(*args)
            assert result is not None
            calls.append(name)
            return result

        return call

    monkeypatch.setattr(transfer, "_volume_kernel", checked)
    return calls


def test_weighted_moments_split_at_four_distinct_crossings_in_either_order():
    require_native()
    from pynbodyext import _native

    # On [-1, 1] integrate clip(3 + 4x, 2, 4) times max(clip(1 - 3x, -2, 3), 0).
    # The four interior cuts are -2/3, -1/4, 1/4 and 1/3.
    f = (np.array([[4.0, 0, 0]]), None, np.array([[2.0, 4.0]]))
    w = (np.array([[-3.0, 0, 0]]), None, np.array([[-2.0, 3.0]]))
    direction = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    integral, total = _native.gradient_moments(
        np.zeros((1, 3)),
        None,
        np.zeros(2, dtype=np.intp),
        np.zeros_like(direction),
        direction,
        np.full(2, 2.0),
        np.full(2, 3.0),
        f,
        np.ones(2),
        w,
    )
    np.testing.assert_allclose(integral, 259 / 48, rtol=2e-15)
    np.testing.assert_allclose(total, 5 / 2, rtol=2e-15)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("limit", [False, True])
def test_strided_samples_and_moments_match_numpy(monkeypatch, periodic, limit):
    require_native()
    rng = np.random.default_rng(291)
    n, m = 151, 1027
    side = np.array([1.1, 0.7, 1.3]) if periodic else None
    index = VoronoiIndex(rng.random((n, 3)), side)
    ids = rng.integers(n, size=2 * m, dtype=np.intp)[::-2]
    mid = rng.normal(size=(3, m)).T
    direction = rng.normal(size=(m, 3))[:, ::-1]
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    lengths = rng.random(m)[::-1]
    sample, weights = rng.normal(size=(m, 2)).T
    sample[::11] = np.nan
    weights[::7] = np.inf

    def model():
        slope = rng.normal(size=(3, n)).T
        offset = rng.normal(size=(n, 3))[::-1] * 0.1
        bounds = np.sort(rng.normal(size=(n, 2)), axis=1)[::-1] if limit else None
        return gradients.LinearField(slope, offset, bounds)

    f, w = model(), model()
    for a in (ids, mid, direction, lengths, sample, weights, f.gradient, w.gradient):
        a.flags.writeable = False

    def evaluate():
        yield f.sample(index, sample, ids, mid)
        for field, weight, weight_model in ((f, None, None), (f, weights, None), (None, weights, w), (f, weights, w)):
            yield from gradients._moments(index, ids, mid, direction, lengths, sample, field, weight, weight_model)

    called = _record_native_calls(monkeypatch)
    actual = list(evaluate())
    assert called == ["gradient_sample"] + ["gradient_moments"] * 4
    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    for result, reference in zip(actual, evaluate(), strict=True):
        np.testing.assert_allclose(result, reference, rtol=2e-13, atol=1e-14)


def test_gradient_buffers_indices_and_alignment():
    require_native()
    from pynbodyext import _native

    sites = np.zeros((2, 3))
    ids = np.array([0, 1], dtype=np.intp)
    field = np.ones(2)
    model = (sites, None, None)
    args = [sites, None, ids, sites, sites, field, field, model, field, model]
    for k, bad in (
        (0, sites[:, :2]),
        (1, field),
        (1, np.zeros(3)),
        (2, ids - 1),
        (2, ids + 1),
        (2, ids[:, None]),
        (3, sites[:1]),
        (4, sites[:, 0]),
        (5, -field),
        (5, field * np.inf),
        (6, field[:1]),
        (7, (sites[:, :2], None, None)),
        (7, (sites, sites[:1], None)),
        (8, field[:, None]),
        (9, (sites, None, sites)),
        (8, None),
    ):
        with pytest.raises(ValueError):
            _native.gradient_moments(*args[:k], bad, *args[k + 1 :])
    shifted = np.ndarray((2, 3), dtype=float, buffer=bytearray(sites.nbytes + 1), offset=1)
    assert _native.gradient_moments(*args[:3], shifted, *args[4:]) is None
    assert _native.gradient_sample(sites, None, ids, sites, field, (sites, shifted, None)) is None
    with pytest.raises(ValueError):
        _native.gradient_sample(sites, None, ids + 1, sites, field, model)
    out = _native.gradient_sample(sites, None, ids[:0], sites[:0], field[:0], model)
    assert out.shape == (0,)


def test_large_broadcast_batch_replays_unresolved_reconstruction():
    require_native()
    from pynbodyext import _native

    n = 32769
    index = VoronoiIndex([[0.0, 0, 0]])
    fit = gradients.LinearField(np.array([[2.0, 0, 0]]), None, None)
    values = np.broadcast_to(3.0, (n,))
    ids = np.zeros(n, dtype=np.intp)
    xyz = np.broadcast_to([1.0, 0, 0], (n, 3))
    args = (index.sites, None, ids, xyz, values, fit._buffers())
    np.testing.assert_array_equal(_native.gradient_sample(*args), np.full(n, 5.0))
    ids[-1] = 1
    with pytest.raises(ValueError):
        _native.gradient_sample(*args)
    ids[-1] = 0
    bad = xyz.copy()
    bad[-1, 0] = 1e308
    assert _native.gradient_sample(index.sites, None, ids, bad, values, fit._buffers()) is None
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="Unresolved linear"):
        fit.sample(index, values, ids, bad)


def test_public_projection_and_render_dispatch_to_gradient_kernels(monkeypatch):
    require_native()
    rng = np.random.default_rng(73)
    sites = rng.random((30, 3))
    volume = VoronoiVolume(sites, boxsize=1, values=rng.normal(size=30), w=rng.random(30))
    fitted = volume.with_gradients("values", "w", conservative=True)
    camera = Camera([0.3, 0.5, 0.7], [0.2, 0.4, 1], [0.8, 0.6], 2, (9, 5))
    tf = TransferFunction().gaussian("values", center=0, sigma=1, color="gold")

    def run(batch):
        return (
            fitted.project(camera, statistic="mean", weight_field="w", batch_size=batch).data,
            fitted.render(camera, tf, batch_size=batch).rgb,
        )

    calls = _record_native_calls(monkeypatch)
    actual = run(64)
    assert calls == ["volume_midpoints", "gradient_moments", "volume_midpoints", "gradient_sample"]
    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    for result, reference in zip(actual, run(7), strict=True):
        np.testing.assert_allclose(result, reference, rtol=2e-13, atol=1e-14)


@pytest.mark.parametrize("unavailable", [True, False])
def test_old_extension_and_declined_batches_retain_periodic_linear_fields(monkeypatch, unavailable):
    fallback = None if unavailable else lambda *args: None
    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: fallback)
    scene = VoronoiVolume([[0, 0, 0]], values=[4], boxsize=2)
    fitted = scene.with_gradients(gradients={"values": [[1, 0, 0]]}, limit=False)
    point = np.array([[3.0, 0, 0]])
    np.testing.assert_allclose(fitted._sample("values", np.array([0]), point), 3)
    camera = Camera(point[0], [0, 0, 1], 1, 1, 1)
    np.testing.assert_allclose(fitted.project(camera).data, 3)
