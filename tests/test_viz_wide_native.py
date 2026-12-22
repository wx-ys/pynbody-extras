"""Checked pybind11 wide-camera geometry and numerical parity with NumPy."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.util.camera import Camera


@pytest.mark.parametrize("fish", [False, True])
def test_native_geometry_and_fallback(monkeypatch, fish):
    require_native()
    from pynbodyext import _native

    camera = (Camera.fisheye if fish else Camera.panorama)([4, 1, 2], [-1, 3, 0.1], 6, (250, 161), near=1)
    kernel = _native.wide_directions
    called = []

    def probe(*args):
        called.append(args)
        return kernel(*args)

    monkeypatch.setattr(_native, "wide_directions", probe)
    native = camera.rays()
    assert called
    monkeypatch.delattr(_native, "wide_directions")
    reference = camera.rays()
    np.testing.assert_allclose(native, reference, rtol=2e-14, atol=2e-14)
    x, y, basis, first, stop, sine = called[0]
    for invalid in (
        (x, y, basis, -1, stop, sine),
        (x, y, basis, first, stop + 1, sine),
        (x, y, basis[:1], 0, 5, sine),
        (x[:1], y, basis, 0, 0, sine),
        (x, y, basis, first, stop, np.nan),
        (x, y, basis, first, stop, 1.1),
        (x[::-1], y, basis, first, stop, sine),
        (x * 1.01, y, basis, first, stop, sine),
        (x, y * 1.01, basis, first, stop, sine),
        (x, y, np.zeros_like(basis), first, stop, sine),
        (x, y, basis[[0, 1, 1]], first, stop, sine),
    ):
        with pytest.raises(ValueError):
            kernel(*invalid)


@pytest.mark.parametrize("size", [50, 110])
def test_tangent_cells_are_exterior(monkeypatch, size):
    require_native()
    from pynbodyext import _native

    # Some corners of the rational 3-4-5 triangle round just inside the disk.
    camera = Camera.fisheye([0] * 3, [0, 0, 1], 1, size)
    x, y = map(np.asarray, camera.edges)
    basis = np.stack([camera.horizontal, camera.vertical, camera.normal])
    directions = _native.wide_directions(x, y, basis, 0, size * size, float(np.sin(np.pi / 4)))
    empty = ~camera.valid_pixels.ravel()
    np.testing.assert_array_equal(directions[empty], np.tile(camera.normal, (empty.sum(), 1)))
    endpoints = camera.rays()[1]
    np.testing.assert_array_equal(endpoints[~empty], directions[~empty])
    monkeypatch.delattr(_native, "wide_directions")
    np.testing.assert_allclose(camera.rays()[1], endpoints, atol=2e-15)
