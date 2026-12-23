"""Check the optional ordered ray kernels against the NumPy implementation."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.imaging.volume import Camera, TransferFunction, render, transfer


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("perspective", [False, True])
def test_native_batches_match_numpy(monkeypatch, periodic, perspective):
    require_native()
    rng = np.random.default_rng(812)
    values = rng.uniform(0, 1, (4, 8, 16)).astype(np.float32)[::-1, :, ::2]
    density = rng.random((8, 8, 4)).T
    density[0, 1] = 0
    density[1, 2] = np.nan
    values[0, 1] = np.nan
    values.flags.writeable = density.flags.writeable = False
    grid = {
        "axes": ("z", "x", "y"),
        "edges": tuple(np.linspace(0, 1, n + 1) ** 1.5 for n in values.shape),
        "include_rightmost": (False, True, True),
        "periodic": periodic,
        "t": SimArray(values, "K", copy=False),
        "rho": np.ma.array(density, mask=density > 0.9),
    }
    tf = (
        TransferFunction()
        .gaussian("t", center="0.5 K", sigma=0.3, color="tomato", weight_field="rho", reference=0.5)
        .tophat("t", lower=0.2, upper=0.7, color="royalblue")
        .opacity("rho", reference=0.1, log=True)
    )
    if perspective:
        camera = Camera.perspective([0.5, 0.5, 2], [-1, 1, -4], (69, 71), 3, (13, 7), near=0.05)
    else:
        camera = Camera([0.5] * 3, [1, -1, 2], [1.5, 2], 2.7, (13, 7))

    native = transfer._volume_kernel
    calls = []

    def checked(name):
        kernel = native(name)
        assert kernel is not None

        def invoke(*args):
            result = kernel(*args)
            assert result is not None
            calls.append(name)
            return result

        return invoke

    monkeypatch.setattr(transfer, "_volume_kernel", checked)
    actual = render(grid, camera, tf, batch_size=20)
    assert calls == ["grid_segments", "volume_composite"] * 5
    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    reference = render(grid, camera, tf)
    for key in ("rgb", "coverage", "transmittance"):
        np.testing.assert_allclose(getattr(actual, key), getattr(reference, key), rtol=2e-13, atol=5e-15)


def test_grid_segments_corner_crossings_clipping_and_empty_rays():
    require_native()
    from pynbodyext import _native

    edges = (np.arange(3.0),) * 3
    args = (edges, (2, 0, 1), (True, False, True), False)
    a = np.array([[0, 0, 0], [-1, -1, -1], [2, 0, 0], [4, 4, 4], [0, 1, 2]], dtype=float)[::-1]
    b = np.array([[2, 2, 2], [3, 3, 3], [2, 0, 2], [4, 4, 5], [2, 1, 2]], dtype=float)[::-1]
    a.flags.writeable = b.flags.writeable = False
    indices, lengths, offsets, distances = _native.grid_segments(*args, a, b)
    np.testing.assert_array_equal(offsets, [0, 2, 2, 2, 4, 6])
    np.testing.assert_array_equal(np.asarray(indices).T, [[1, 0, 1], [1, 1, 1]] + [[0, 0, 0], [1, 1, 1]] * 2)
    np.testing.assert_allclose(lengths, [1, 1] + [np.sqrt(3)] * 4)
    np.testing.assert_allclose(distances, np.linalg.norm(b - a, axis=1))
    for invalid in (a, b[:, :2], b[:1], np.full_like(a, np.inf)):
        with pytest.raises(ValueError):
            _native.grid_segments(*args, a, invalid)
    with pytest.raises(ValueError):
        _native.grid_segments(edges, (1, 1, 2), *args[2:], a, b)
    with pytest.raises(ValueError):
        _native.grid_segments((edges[0][::-1], *edges[1:]), *args[1:], a, b)


def test_composite_ragged_strided_empty_masked_and_opaque(monkeypatch):
    require_native()
    from pynbodyext import _native

    rng = np.random.default_rng(4552)
    counts = np.array([0, 1, 1, 2, 0, 3, 7, 9, 255, 256, 257, 0, 2047], dtype=np.intp)
    offsets = np.repeat(np.r_[0, counts.cumsum()], 2)[::2]
    emission = rng.random((3, offsets[-1])).T
    opacity = 10 ** rng.uniform(-14, 1, offsets[-1])
    opacity[0] = 1e100
    lengths = rng.random(offsets[-1])[::-1]
    lengths[3::5] = 0
    for array in (emission, opacity, lengths, offsets):
        array.flags.writeable = False
    actual = _native.volume_composite(emission, opacity, lengths, offsets)
    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    reference = transfer._composite(emission.copy(), opacity, lengths, offsets)
    for out, expected in zip(actual, reference, strict=True):
        np.testing.assert_allclose(out, expected, rtol=2e-14, atol=0)


def test_composite_invalid_buffers_and_overflow():
    require_native()
    from pynbodyext import _native

    kernel = _native.volume_composite
    rgb, x, offsets = np.ones((2, 3)), np.ones(2), np.array([0, 2], dtype=np.intp)
    for invalid in ([1, 2], [0, 3, 2], [0, -1, 2], [0, 1], []):
        with pytest.raises(ValueError):
            kernel(rgb, x, x, np.asarray(invalid, dtype=np.intp))
    for bad in (np.nan, -1.0, np.inf):
        with pytest.raises(ValueError):
            kernel(rgb * bad, x, x, offsets)
        with pytest.raises(ValueError):
            kernel(rgb, x * bad, x, offsets)
        with pytest.raises(ValueError):
            kernel(rgb, x, x * bad, offsets)
    for args in ((rgb[:, :2], x, x), (rgb, x[:1], x), (rgb, x, x[:, None])):
        with pytest.raises(ValueError):
            kernel(*args, offsets)
    with pytest.raises(ValueError, match="finite"):
        kernel(rgb, x * 1e308, x, offsets)
    with pytest.raises(ValueError, match="finite"):
        kernel(rgb * 1e308, x * 0, x, offsets)


def test_native_declines_misaligned_inputs():
    require_native()
    from pynbodyext import _native

    storage = np.empty(1 + 6 * np.dtype(float).itemsize, dtype=np.uint8)
    shifted = np.ndarray((2, 3), dtype=float, buffer=storage, offset=1)
    shifted.fill(0)
    assert not shifted.flags.aligned
    edges = (np.arange(3.0),) * 3
    assert _native.grid_segments(edges, (0, 1, 2), (True,) * 3, False, shifted, np.ones((2, 3))) is None
    assert _native.volume_composite(shifted, np.ones(2), np.ones(2), np.arange(3, dtype=np.intp)) is None


@pytest.mark.parametrize("missing", [True, False])
def test_older_extension_or_declined_batch(monkeypatch, missing):
    if missing:
        monkeypatch.setattr("pynbodyext._native", object(), raising=False)
    else:
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: lambda *args: None)
    grid = {"axes": ("x", "y", "z"), "edges": (np.arange(3.0),) * 3}
    camera = Camera([1, 1, 1], [1, 1, 1], 0.1, 1.5, (2, 2))
    frame = render(grid, camera, TransferFunction().constant(color="red"))
    np.testing.assert_allclose(frame.rgb[..., 0], 1.5)
    np.testing.assert_allclose(frame.transmittance, 1)
    np.testing.assert_allclose(frame.coverage, 1)
