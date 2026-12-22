"""Cartesian post-processing in physical grid order and in image order."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray
from scipy.ndimage import gaussian_filter

from pynbodyext.calculate import VolumeData
from pynbodyext.calculate.bins import _volume_ops as ops


def grid(*, periodic=False, regular=True):
    edges = ([-1, 0, 1], [0, 2, 4, 6, 8] if regular else [0, 1, 3, 7, 8], [1, 1.5, 2, 2.5])
    data = np.arange(48.0).reshape((2, 4, 6))[:, ::-1, ::2]
    return VolumeData(
        axes=("z", "x", "y"),
        edges=tuple(SimArray(e, "kpc") for e in edges),
        include_rightmost=(False, True, True),
        periodic=periodic,
        values=SimArray(data, "K"),
        mass=SimArray(data + 1, "Msol"),
    )


@pytest.fixture(params=["reference", "native"])
def backend(request, monkeypatch):
    if request.param == "reference":
        monkeypatch.setattr(ops, "_volume_kernel", lambda name: None)
    else:
        require_native()
        assert ops._volume_kernel("volume_smooth") and ops._volume_kernel("volume_gradient")


@pytest.mark.parametrize("i,axis", enumerate("zxy"))
def test_physical_slice_orientation(i, axis):
    source = grid(regular=False)
    image = ops.slice_volume(source, axis, np.int64(-1), "mass")
    a, b = [j for j in range(3) if j != i]
    assert (image.x_label, image.y_label) == (source.axes[a], source.axes[b])
    np.testing.assert_array_equal(image.data, np.take(np.asarray(source["mass"]), -1, axis=i).T)
    assert not np.shares_memory(source["mass"], image.data)
    np.testing.assert_allclose(image.x_edges, source.edges[a])
    np.testing.assert_allclose(image.y_edges, source.edges[b])
    assert image.units.ratio("Msol") == image.x_units.ratio("kpc") == image.y_units.ratio("kpc") == 1


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("sigma", [0.0, 0.75, 3.5])
def test_masked_anisotropic_pixels_and_wraps(backend, periodic, sigma):
    source = grid(periodic=periodic)
    data = source["values"]
    data[0, 1, 2] = np.inf
    data[1, 1, 1] = np.nan
    source["values"] = np.ma.array(data, mask=np.asarray(data) == 18)
    saved = np.asarray(data).copy()
    valid = np.isfinite(saved) & ~source["values"].mask
    source["values"].flags.writeable = False
    result = ops.smooth_volume(source, SimArray(sigma * 1000, "pc"))
    widths = sigma / np.array([1, 2, 0.5])
    mode = "wrap" if periodic else "constant"
    numerator = gaussian_filter(np.where(valid, saved, 0), widths, mode=mode)
    weight = gaussian_filter(valid.astype(float), widths, mode=mode)
    expected = np.full_like(saved, np.nan)
    np.divide(numerator, weight, out=expected, where=valid)
    np.testing.assert_allclose(result["values"], expected, rtol=1e-13)
    assert result["values"].units.ratio("K") == 1
    assert isinstance(result, VolumeData) and result.periodic == periodic
    assert result["mass"] is source["mass"]
    np.testing.assert_array_equal(data, saved)


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("i,axis", enumerate("zxy"))
def test_gradient_on_cell_centres(backend, periodic, i, axis):
    source = grid(periodic=periodic, regular=False)
    edges = np.asarray(source.edges[i])
    x = (edges[1:] + edges[:-1]) / 2
    f = np.asarray(source["mass"]) ** 2
    source["mass"] = SimArray(f, "Msol")
    result = ops.gradient_volume(source, axis, "mass")
    if periodic:
        period = edges[-1] - edges[0]
        padded = np.take(f, np.arange(-1, len(x) + 1) % len(x), axis=i)
        xs = np.r_[x[-1] - period, x, x[0] + period]
        expected = np.take(np.gradient(padded, xs, axis=i), np.arange(1, len(x) + 1), axis=i)
    else:
        expected = np.gradient(f, x, axis=i)
    np.testing.assert_allclose(result["mass"], expected, atol=1e-12)
    assert result["mass"].units.ratio("Msol kpc^-1") == 1
    assert result["values"] is source["values"]
    np.testing.assert_array_equal(source["mass"], f)


def test_invalid_stencil_and_empty_support(backend):
    source = grid()
    source["values"][0, 1, 0] = np.inf
    values = ops.gradient_volume(source, "x")["values"]
    assert np.isnan(values[0, :3, 0]).all() and np.isfinite(values[0, 3, 0])
    source["values"][:] = np.nan
    assert np.isnan(ops.smooth_volume(source, "1 kpc")["values"]).all()


def test_invalid_grid_requests():
    source = grid(regular=False)
    for index in (1.1, True, np.bool_(False), np.ma.array(1, mask=True), "2"):
        with pytest.raises(TypeError):
            ops.slice_volume(source, "x", index)
    for index in (-5, 4):
        with pytest.raises(IndexError):
            ops.slice_volume(source, "x", index)
    with pytest.raises(ValueError, match="axis"):
        ops.gradient_volume(source, "r")
    with pytest.raises(ValueError, match="uniform"):
        ops.smooth_volume(source, 1)
    for sigma in (np.nan, -1, [1], True, np.ma.masked):
        with pytest.raises(ValueError):
            ops.smooth_volume(grid(), sigma)
    source["values"] = source["values"][:, :1]
    with pytest.raises(ValueError, match="shape"):
        ops.gradient_volume(source, "x")
    source["edges"] = (source.edges[0], source.edges[1][:2], source.edges[2])
    with pytest.raises(ValueError, match="two"):
        ops.gradient_volume(source, "x")


def test_extreme_support_and_spacing():
    # Huge finite-box widths reduce to a uniform mean over the available cells.
    source = grid()
    np.testing.assert_allclose(ops.smooth_volume(source, 1e100)["values"], np.mean(source["values"]))
    with pytest.raises(ValueError, match="periodic"):
        ops.smooth_volume(grid(periodic=True), 1e100)
    source["edges"] = (np.array([0.0, 1e-310, 2e-310]), *source.edges[1:])
    with pytest.raises(ValueError, match="spacing"):
        ops.gradient_volume(source, "z")
