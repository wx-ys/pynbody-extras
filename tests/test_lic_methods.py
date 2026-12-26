"""All steady LIC variants share the same image, panel and replay contracts."""

import numpy as np
import pytest

from pynbodyext.imaging.image import ImageData, line_integral_convolution as lic
from pynbodyext.extensions.posts.lic import LineIntegralConvolution

METHODS = ["classic", "fast", "enhanced", "olic", "frolic"]


@pytest.mark.parametrize("method", METHODS)
def test_options_shared_by_maps_panels_and_recipes(method):
    from matplotlib import pyplot as plt
    from pynbodyext import viz
    from pynbodyext.calculate import Bin1D, CalculatorBase
    from pynbody import new
    from pynbody.array import SimArray

    y, x = np.mgrid[0:15, 0:24]
    gas = new(gas=x.size)
    gas["pos"] = SimArray(np.stack((x + 0.5, y + 0.5, x * 0), axis=-1).reshape(-1, 3), "kpc")
    gas["vel"] = SimArray(np.stack((9 - y, x - 12, x * 0), axis=-1).reshape(-1, 3), "km s^-1")
    keys = ("vx.mean", "vy.mean")
    source = (Bin1D("x", 0, 24, 24) @ Bin1D("y", 0, 15, 15)).select(*keys)
    maps = source(gas)
    u, v = (maps[k].image for k in keys)
    opts = dict(method=method, steps=4, step=0.75, seed=9)
    if method in {"olic", "frolic"}:
        opts["density"] = 0.025
    expected = lic(u, v, **opts)
    assert expected.ops[-1].params["method"] == method
    assert np.isnan(expected.data[9, 12]) and np.isnan(expected.data).sum() == 1
    assert 0 <= np.nanmin(expected.data) < np.nanmax(expected.data) <= 1
    op = LineIntegralConvolution(*keys, **opts)
    plan = op(source)
    if method != "classic":
        assert plan.signature_key != LineIntegralConvolution(*keys, steps=4, step=0.75, seed=9)(source).signature_key
    np.testing.assert_allclose(CalculatorBase.from_key(plan.signature_key)(gas).data, expected.data)
    panel = viz.panels({"u": u, "v": v}, fields=["u"])["u"]
    try:
        layer = panel.lic("u", "v", **opts)
        np.testing.assert_allclose(layer.get_array().filled(np.nan), expected.data)
    finally:
        plt.close(panel.ax.figure)


def test_enhanced_is_two_pass_with_a_mask_safe_laplacian():
    from pynbodyext.imaging.image._lic_core import _trace

    a = np.ones((6, 11))
    a[:, 4] = np.nan
    first = lic(a, 0 * a, kernel="box", steps=2, seed=121)
    p = first.data
    hp = np.zeros_like(p)
    for i, j in np.ndindex(p.shape):
        around = p[max(0, i - 1) : i + 2, max(0, j - 1) : j + 2]
        hp[i, j] = np.nansum(p[i, j] - around)
    texture = lic(a, 0 * a, method="enhanced", kernel="box", steps=2, seed=121)
    expected = _trace(a.astype(complex), hp, 2, 1, "box")
    np.testing.assert_allclose(texture.data, 0.5 + expected / 16)
    assert not np.allclose(texture.data, first.data, equal_nan=True)


@pytest.mark.parametrize(
    "settings",
    [
        dict(method="uflic"),
        dict(method="unknown"),
        dict(method="olic", kernel="hann"),
        dict(method="fast", density=0.2),
        dict(method="frolic", density=0),
        dict(method="olic", density=np.nan),
    ],
)
def test_invalid_method_options(settings):
    with pytest.raises(ValueError):
        lic([[1]], [[2]], **settings)
    with pytest.raises(ValueError):
        LineIntegralConvolution("u", "v", **settings)


def test_default_and_explicit_classic_are_identical():
    x = ImageData(np.ones((4, 9)))
    np.testing.assert_array_equal(lic(x, x).data, lic(x, x, method="classic", kernel="hann").data)
