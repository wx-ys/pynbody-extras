"""Geometry reuse across independent LIC renderings and detector changes."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.imaging.image import ImageData, LICCache, line_integral_convolution as lic
from pynbodyext.util import deps


def _field():
    y, x = np.indices((45, 56), dtype=float)
    u, v = 21.7 - y, x - 27.3
    u[12:16, 20] = np.nan
    return u, v


@pytest.mark.parametrize("method", ["classic", "enhanced", "fast", "olic", "frolic"])
def test_cache_reuses_geometry_and_recomputes_pixels(method):
    require_native()
    u, v = _field()
    opts = {"method": method, "steps": 8, "step": 0.8}
    cache = LICCache()
    first = lic(u, v, seed=8, cache=cache, **opts)
    assert cache.hits == 0 and cache.misses == 1
    assert 0 < cache.nbytes <= cache.max_bytes
    seed = 8 if method == "frolic" else 9
    if method in ("classic", "enhanced", "fast"):
        opts["kernel"] = "box"
    second = lic(u.copy(), v, seed=seed, cache=cache, **opts)
    expected = lic(u, v, seed=seed, **opts)
    np.testing.assert_array_equal(second.data, expected.data)
    assert expected.ops == second.ops
    assert not np.shares_memory(first.data, second.data)
    assert cache.hits == 1 and cache.misses == 1
    if method != "frolic":
        assert not np.allclose(first.data, second.data, equal_nan=True)
    u[4, 3] *= -1
    np.testing.assert_array_equal(lic(u, v, cache=cache, **opts).data, lic(u, v, **opts).data)
    assert cache.misses == 2
    cache.clear()
    assert cache.hits == cache.misses == cache.nbytes == 0


def test_dense_geometry_shared_and_new_output_metadata_kept():
    require_native()
    cache = LICCache()
    u, v = _field()
    for method in ("classic", "enhanced", "olic"):
        a = ImageData(u, label=method)
        b = ImageData(v)
        opts = {"method": method, "steps": 5, "seed": 27}
        got, expected = lic(a, b, cache=cache, **opts), lic(a, b, **opts)
        np.testing.assert_array_equal(got.data, expected.data)
        assert got.ops[-1].params["horizontal"] == method
    assert (cache.misses, cache.hits) == (1, 2)
    mask = np.ones(u.shape, dtype=bool)
    mask[:, 3] = False
    for opts in ({"mask": mask, "steps": 5}, {"steps": 7}, {"steps": 7, "step": 0.5}, {"method": "fast"}):
        np.testing.assert_array_equal(lic(u, v, cache=cache, **opts).data, lic(u, v, **opts).data)
    assert cache.misses == 5


def test_sparse_sites_and_detector_spacing_invalidate():
    require_native()
    u, v = _field()
    cache = LICCache()
    for seed, density in ((1, 0.05), (1, 0.25), (10, 0.25)):
        opts = {"seed": seed, "density": density, "method": "frolic"}
        np.testing.assert_array_equal(lic(u, v, cache=cache, **opts).data, lic(u, v, **opts).data)
    for dy in (10, 20):
        a = ImageData(u, extent=(0, 10, 0, dy))
        b = a.with_data(v)
        np.testing.assert_array_equal(lic(a, b, cache=cache).data, lic(a, b).data)
    assert (cache.hits, cache.misses) == (0, 5)


@pytest.mark.parametrize("method", ["fast", "classic", "frolic"])
def test_cache_too_small_and_missing_extension(monkeypatch, method):
    u, v = _field()
    for budget in (0, 3, u.size * 17 + 100):
        cache = LICCache(max_bytes=budget)
        for _ in range(2):
            np.testing.assert_array_equal(lic(u, v, cache=cache, method=method).data, lic(u, v, method=method).data)
        assert not cache.nbytes and cache.hits == 0
    monkeypatch.setattr(deps, "_native_symbol", lambda name: None)
    cache = LICCache()
    np.testing.assert_array_equal(lic(u, v, cache=cache, method=method).data, lic(u, v, method=method).data)
    assert not cache.nbytes


def test_budget_and_type_validation():
    for wrong in (False, -1, 0.25, "100"):
        with pytest.raises((ValueError, TypeError)):
            LICCache(max_bytes=wrong)
    with pytest.raises(TypeError, match="LICCache"):
        lic(*_field(), cache=True)


def test_fast_native_route_does_not_use_python_batches_or_numpy_scatter(monkeypatch):
    require_native()
    from pynbodyext.imaging.image import _lic_fast

    def fail(*args):
        pytest.fail("Fast LIC dispatched a Python seed batch")

    monkeypatch.setattr(_lic_fast, "_seed_batches", fail)
    u, v = _field()
    cache = LICCache()
    for obj in (None, cache, cache):
        assert np.isfinite(lic(u, v, method="fast", cache=obj).data[0, 0])


def test_panel_passes_cache():
    require_native()
    from matplotlib import pyplot as plt

    from pynbodyext import viz

    u, v = _field()
    cache = LICCache()
    panel = viz.panels({"u": ImageData(u), "v": ImageData(v)}, fields=["u"])["u"]
    try:
        for seed in (1, 2):
            layer = panel.lic("u", "v", cache=cache, method="fast", seed=seed)
            expected = lic(u, v, seed=seed, method="fast")
            np.testing.assert_array_equal(layer.get_array().filled(np.nan), expected.data)
        assert cache.hits == 1
    finally:
        plt.close(panel.ax.figure)
