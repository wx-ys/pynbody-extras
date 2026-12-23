"""Fused display and two-band comparisons on borrowed strided image channels."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.plot.image import ImageData
from pynbodyext.imaging.volume import transfer


@pytest.mark.parametrize("softening", [None, 0.35])
def test_native_rgb_ratio_colour_match_reference_on_strides_and_missing_data(monkeypatch, softening):
    require_native()
    from pynbodyext.imaging.volume import MultibandImage

    rng = np.random.default_rng(27)
    r = rng.normal(size=(277, 310))[::-1, ::-1]
    g = rng.normal(size=(310, 277)).astype(np.float32).T
    b = np.broadcast_to(np.array(0.0), r.shape)
    r[0, :4] = [np.nan, 0, -1, np.inf]
    g[0, :4] = [1, 0, -1, 1]
    r.flags.writeable = g.flags.writeable = False
    obs = MultibandImage({k: ImageData(x) for k, x in zip("RGB", (r, g, b), strict=True)})
    original = transfer._volume_kernel
    calls = []

    def checked(name):
        def run(*args):
            result = original(name)(*args)
            assert result is not None
            calls.append(name)
            return result

        return run

    def products():
        return obs.to_rgb(white=1.4, softening=softening), obs.ratio("R", "G").data, obs.color("R", "G").data

    monkeypatch.setattr(transfer, "_volume_kernel", checked)
    actual = products()
    assert calls == ["multiband_rgb", "multiband_compare", "multiband_compare"]
    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    for native, reference in zip(actual, products(), strict=True):
        np.testing.assert_allclose(native, reference, rtol=3e-14, atol=2e-15)


def test_native_buffer_checks_and_declined_fallback():
    require_native()
    from pynbodyext import _native
    from pynbodyext.imaging.volume import MultibandImage

    rgb, compare = _native.multiband_rgb, _native.multiband_compare
    a = np.ones((2, 3))
    for invalid in (np.ones(2), a.T):
        with pytest.raises(ValueError):
            rgb(a, a, invalid, 1, None)
        with pytest.raises(ValueError):
            compare(a, invalid, 1, True)
    for number in (-2, 0, np.nan, np.inf):
        with pytest.raises(ValueError):
            rgb(a, a, a, number, None)
        with pytest.raises(ValueError):
            rgb(a, a, a, 1, number)
        with pytest.raises(ValueError):
            compare(a, a, number, True)
    shifted = np.ndarray(a.shape, dtype=float, buffer=bytearray(a.nbytes + 1), offset=1)
    shifted.fill(0.25)
    assert not shifted.flags.aligned
    for unsupported in (shifted, shifted.astype(">f8"), shifted.astype(np.int64)):
        assert rgb(a, a, unsupported, 1, None) is None
        assert compare(a, unsupported, 1, False) is None
    obs = MultibandImage({"a": ImageData(a), "b": ImageData(shifted), "c": ImageData(a)})
    np.testing.assert_allclose(obs.to_rgb(softening=1)[..., 1], 0.25)
    np.testing.assert_allclose(obs.ratio("a", "b").data, 4)
