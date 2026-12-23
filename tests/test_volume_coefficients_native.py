"""Compare the shared per-segment gas coefficients with NumPy and analytic windows."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.imaging.volume import TransferFunction, transfer


@pytest.mark.parametrize("scalar", [np.float32, np.int64, np.uint32])
def test_numpy_scalars_work_on_both_sides_of_dispatch_threshold(scalar):
    require_native()
    tf = TransferFunction().constant(color="blue", strength=scalar(2), weight_field="w", reference=scalar(2))
    tf = tf.tophat("w", lower=scalar(1), upper=scalar(2), color="red")
    for n in (1, 4096):
        rgb, _, _ = tf.compose({"w": np.ones(n)}, np.ones(n), np.array([0, n]))
        np.testing.assert_allclose(rgb, [[n, 0, n]])


@pytest.mark.parametrize("log", [True, False])
def test_large_multilayer_transfer_dispatch_and_numpy_parity(monkeypatch, log):
    require_native()
    rng = np.random.default_rng(572)
    n = 65536
    speed = rng.normal(500, 1000, n)[::-1]
    speed[:4] = [np.nan, np.nan, 1000, 2000]
    rho = rng.random(n * 2).astype("f4")[::2]
    rho[:4] = [0, 1, 1, 1]
    rho[23::110] = np.inf
    speed.flags.writeable = rho.flags.writeable = False
    fields = {
        "speed": SimArray(speed, "m s^-1", copy=False),
        "rho": SimArray(rho, "Msol kpc^-3", copy=False),
        "x": np.ma.array(rng.random(n), mask=np.arange(n) % 67 == 10),
    }
    tf = (
        TransferFunction()
        .constant(color="red", strength=0.25)
        .gaussian(
            "speed",
            center="1 km s^-1",
            sigma=0.4 if log else "1 km s^-1",
            color="green",
            weight_field="rho",
            reference="1e-9 Msol pc^-3",
            log=log,
        )
        .tophat("speed", lower=1000, upper=2000, color="blue", weight_field="rho", reference=1)
        .constant(color="red", weight_field="x", reference=1)
        .opacity("rho", reference=1, log=log)
    )
    lengths = rng.random(n)
    offsets = np.r_[np.arange(5), np.arange(4, n, 43), n].astype(np.intp)
    lookup = transfer._volume_kernel
    calls = []

    def checked(*args):
        result = lookup("volume_coefficients")(*args)
        assert result is not None
        calls.append(result)
        return result

    def select(kernel):
        monkeypatch.setattr(transfer, "_volume_kernel", lambda k: kernel if k == "volume_coefficients" else lookup(k))

    select(checked)
    actual = tf._integrate(fields, lengths, offsets)
    assert len(calls) == 1
    emission, opacity, path = calls[0]
    np.testing.assert_array_equal(path[:2], [lengths[0], 0])
    np.testing.assert_array_equal(emission[2:4, 2], [1, 0])
    assert opacity[1] == 0
    for kernel in (None, lambda *args: None):
        select(kernel)
        expected = tf._integrate(fields, lengths, offsets)
        for value, ref in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, ref, rtol=2e-13, atol=1e-14)


def test_native_coefficients_reject_invalid_shapes_and_replay_unsafe_inputs():
    require_native()
    from pynbodyext import _native

    kernel = _native.volume_coefficients
    lengths = np.ones(4096)
    layer = (None, 1.0, lengths, 1.0, None, 0.0, 0.0, None, False)
    with pytest.raises(ValueError):
        kernel(lengths[:-1], [layer])
    with pytest.raises(ValueError):
        kernel(lengths[:, None], [layer])
    shifted = np.ndarray(lengths.shape, float, buffer=bytearray(lengths.nbytes + 1), offset=1)
    assert kernel(shifted, [layer]) is None
    transfer_fn = TransferFunction().opacity("rho", reference=0.5)
    for bad, match in ((-1.0, "rho"), (1e308, "finite")):
        with pytest.raises(ValueError, match=match):
            transfer_fn.compose({"rho": np.full(len(lengths), bad)}, lengths, np.array([0, len(lengths)]))
