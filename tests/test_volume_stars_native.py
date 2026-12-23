"""Compare native foreground attenuation and the original NumPy stellar renderer."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import VolumeData
from pynbodyext.imaging.volume import Camera, StellarLayer, TransferFunction, VoronoiVolume, transfer
from pynbodyext.imaging.volume.stars import _Sources


@pytest.mark.parametrize("cartesian", [True, False])
def test_stars_use_native_batches_and_replay_older_or_declined_kernel(monkeypatch, cartesian):
    require_native()
    rng = np.random.default_rng(481)
    if cartesian:
        edges = (np.linspace(-1, 1, 4),) * 3
        rho = SimArray(rng.random((3, 3, 3)), "Msol kpc^-3")
        gas = VolumeData(axes=("z", "x", "y"), edges=edges, rho=rho)
    else:
        sites = rng.uniform(-1, 1, (13, 3))
        gas = VoronoiVolume(sites, rho=SimArray(rng.random(13), "Msol kpc^-3"))
    camera = Camera([0, 0, 0], [1, 2, 3], (4, 3), 5, (17, 9))
    stars = StellarLayer(rng.uniform(-1.5, 1.5, (400, 3)), rng.random((400, 3)))
    tf = TransferFunction().constant(color="teal").opacity("rho", reference=2)
    tf = tf.dust("rho", kappa=SimArray([0.5, 2, 3], "kpc^2 Msol^-1"))
    lookup = transfer._volume_kernel
    kernel = lookup("stellar_light")
    assert kernel is not None
    batches = []

    def checked(first, *args):
        batches.append(first)
        result = kernel(first, *args)
        assert result is not None
        return result

    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: checked if name == "stellar_light" else lookup(name))
    actual = gas.render(camera, tf, stars=stars, batch_size=11)
    assert len(batches) > 1
    for fallback in (None, lambda *args: None):
        monkeypatch.setattr(
            transfer,
            "_volume_kernel",
            lambda name, fallback=fallback: fallback if name == "stellar_light" else lookup(name),
        )
        expected = gas.render(camera, tf, stars=stars)
        for attr in ("rgb", "transmittance", "coverage"):
            np.testing.assert_allclose(getattr(actual, attr), getattr(expected, attr), rtol=3e-13, atol=1e-14)


@pytest.mark.parametrize("grey", [True, False])
def test_stellar_ragged_strided_opaque_partial_and_missed_rays(monkeypatch, grey):
    require_native()
    from pynbodyext import _native

    rng = np.random.default_rng(148)
    # The first ray must not swallow the weak depths of the next one.
    offsets = np.repeat(np.array([0, 1, 3, 3, 9, 310], dtype=np.intp), 2)[::2]
    pixel = np.repeat(np.array([21, 22, 23, 25], dtype=np.intp), [1, 5, 1, 1000])
    depth = rng.uniform(0, 200, len(pixel))[::-1]
    depth[:7] = [1, 4, 0, 1.5, 1, 2, 1]
    light = rng.random((3, len(pixel))).T
    lengths = rng.random(310)[::-1]
    lengths[:3] = 1
    opacity = rng.random((3, 310)).T
    opacity[0] = 1e250
    if grey:
        opacity = opacity[:, 0]
    entry = np.array([0.0, 1.0, np.inf, 1.0, 0.0])
    for array in (pixel, depth, light, lengths, offsets, opacity, entry):
        array.flags.writeable = False
    actual = _native.stellar_light(21, pixel, depth, light, lengths, offsets, opacity, entry)
    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    expected = np.zeros((5, 3))
    _Sources(pixel, depth, light).add(21, expected, lengths, offsets, opacity, entry)
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=0)
    np.testing.assert_array_equal(actual[2], light[6])
    np.testing.assert_array_equal(actual[[0, 3]], 0)


def test_stellar_high_optical_depth_preserves_partial_chord():
    require_native()
    from pynbodyext import _native

    # Interpolating the chord fraction first can move tau by an ulp and
    # magnify roundoff when a very bright star sits behind dense dust.
    result = _native.stellar_light(
        0,
        np.zeros(1, dtype=np.intp),
        np.ones(1),
        np.full((1, 3), 1e280),
        np.array([1.3]),
        np.arange(2, dtype=np.intp),
        np.array([650.0]),
        None,
    )
    np.testing.assert_allclose(result, 1e280 * np.exp(-650.0), rtol=1e-14)


def test_stellar_light_checks_buffers_and_overflow():
    require_native()
    from pynbodyext import _native

    pixels = np.array([7, 8], dtype=np.intp)
    offsets = np.arange(3, dtype=np.intp)
    rgb, x = np.ones((2, 3)), np.ones(2)
    kernel = _native.stellar_light
    args = [7, pixels, x, rgb, x, offsets, rgb, None]
    for position, invalid in enumerate(
        (
            [-1],
            [pixels - 1, pixels + 1, pixels[::-1], pixels[:, None]],
            [x[:1], -x, x * np.inf],
            [rgb[:1], rgb[:, :2], -rgb, rgb * np.nan],
            [x[:1], -x, x * 0, x * np.nan],
            [np.array(a, dtype=np.intp) for a in ([], [1, 2], [0, 1], [0, 3, 2], [0, -1, 2])],
            [rgb[:1], rgb[:, :2], x[:, None, None], -x, rgb * np.inf],
            [x[:1], -x, x * np.nan],
        )
    ):
        for bad in invalid:
            with pytest.raises(ValueError):
                kernel(*args[:position], bad, *args[position + 1 :])
    with pytest.raises(ValueError, match="optical depths"):
        kernel(7, pixels, x, rgb, x * 2, offsets, x * 1e308, None)
    with pytest.raises(ValueError, match="intensities"):
        kernel(7, pixels * 0 + 7, x, rgb * 1e308, x, offsets, x * 0, None)
    shifted = np.ndarray((2,), dtype=float, buffer=bytearray(17), offset=1)
    assert kernel(*args[:-1], shifted) is None
    np.testing.assert_array_equal(kernel(7, pixels[:0], x[:0], rgb[:0], x, offsets, x, None), np.zeros((2, 3)))
