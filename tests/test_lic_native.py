"""The optional LIC kernels preserve the public recipe, field and random sequence."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.imaging.image import LICCache, line_integral_convolution
from pynbodyext.util import deps


@pytest.mark.parametrize(("scale", "slope"), [(1e-320, 0.0), (1.7e308, 1.0)])
@pytest.mark.parametrize("method", ["classic", "fast"])
def test_finite_extreme_vectors_preserve_direction_and_support(monkeypatch, scale, slope, method):
    require_native()
    u = np.ones((5, 8))
    v = u * slope
    opts = {"method": method, "steps": 2, "seed": 37}
    expected = line_integral_convolution(u, v, **opts).data
    cache = LICCache()
    for backend in (None, cache, cache):
        actual = line_integral_convolution(u * scale, v * scale, cache=backend, **opts)
        np.testing.assert_allclose(actual.data, expected, atol=2e-12, rtol=0)
    assert cache.hits == 1
    monkeypatch.setattr(deps, "_native_symbol", lambda name: None)
    reference = line_integral_convolution(u * scale, v * scale, **opts)
    np.testing.assert_allclose(reference.data, expected, atol=2e-12, rtol=0)


def test_kernel_failure_is_not_silently_retried(monkeypatch):
    def reject(*args):
        raise RuntimeError("LIC kernel error")

    monkeypatch.setattr(deps, "_native_symbol", lambda name: reject)
    with pytest.raises(RuntimeError, match="LIC kernel error"):
        line_integral_convolution([[1, 1]], [[0, 0]])


@pytest.mark.parametrize("method", ["classic", "enhanced", "olic", "frolic"])
@pytest.mark.parametrize("shape", [(33, 29), (89, 147), (1, 25)])
def test_native_reference_and_repeatability(monkeypatch, method, shape):
    require_native()
    from pynbodyext import _native

    name = "lic_disks" if method == "frolic" else "lic_trace"
    original = getattr(_native, name)
    counts = []

    def record(*args):
        counts.append(1)
        return original(*args)

    monkeypatch.setattr(_native, name, record)
    y, x = np.indices(shape, dtype=float)
    u, v = ((1.7 - y) / 2)[:, ::-1], (x - 4.75)[:, ::-1]
    u[:, 6] = np.nan
    u[0, 12] = v[0, 12] = 0
    u.flags.writeable = v.flags.writeable = False
    opts = {"method": method, "steps": 13, "step": 0.8, "seed": 47}
    if method in ("olic", "frolic"):
        opts["density"] = 0.08
    actual = line_integral_convolution(u, v, **opts)
    assert len(counts) == (2 if method == "enhanced" else 1)
    np.testing.assert_array_equal(actual.data, line_integral_convolution(u, v, **opts).data)
    monkeypatch.setattr(deps, "_native_symbol", lambda name: None)
    ref = line_integral_convolution(u, v, **opts)
    np.testing.assert_allclose(actual.data, ref.data, rtol=0, atol=2e-12)
    assert actual.ops[-1].params == ref.ops[-1].params


def test_lic_kernel_inputs_and_bounds():
    require_native()
    from pynbodyext import _native

    field = np.ones((3, 9), dtype=complex)
    noise = np.arange(27, dtype=float).reshape(field.shape)
    w = np.ones(2)
    for args in [
        (field, noise.T, w, 1),
        (field, noise, w[:0], 1),
        (field, noise, w, np.nan),
        (field.ravel(), noise, w, 0.2),
        (field, noise, w[None, :], 1),
    ]:
        with pytest.raises(ValueError):
            _native.lic_trace(*args, False)
    with pytest.raises(ValueError):
        _native.lic_disks(field, noise, -1, 0.5)
    with pytest.raises(ValueError):
        _native.lic_disks(field, noise.T, 3, 0.5)
    source = np.ndarray(field.shape, dtype=complex, buffer=bytearray(field.nbytes + 1), offset=1)
    source[:] = field
    source.flags.writeable = False
    actual = _native.lic_trace(source, noise[:, ::-1], w, 1, False)
    np.testing.assert_allclose(actual[0], [np.mean(noise[0, ::-1][max(0, i - 2) : i + 3]) for i in range(9)])
