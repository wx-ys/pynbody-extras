"""Trace actual particle buffers and outputs at the optional measurement boundary."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins._measurements import _deposition
from pynbodyext.calculate.bins.arrays import BinsArray
from pynbodyext.extensions._shared import grid_rays
from pynbodyext.properties import ParticleDeposit, PPVCube


@pytest.fixture
def native():
    require_native()
    from pynbodyext import _native

    return _native


def particles(dtype=np.float32):
    sim = pynbody.new(gas=6)
    for field in ("pos", "vel", "mass"):
        del sim[field]
    sim["pos"] = SimArray(
        np.array([[1, 1, 0], [0, 0, 0], [3, 4, 5], [0.2, 0.3, 0], [0, 1, 0], [1, 0, 0]], dtype), "kpc"
    )
    sim["vel"] = SimArray(np.arange(18, dtype=dtype).reshape(6, 3) / 7, "km s^-1")
    sim["mass"] = SimArray(np.arange(1, 7, dtype=dtype) / 3, "Msol")
    sim["smooth"] = SimArray(np.array([1e-5, 1.2, 1e-5, 0.21, 0.1, 0.04], dtype), "kpc")
    return sim


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("weighted", [True, False])
def test_percentile_gathers_directly_from_snapshot(native, monkeypatch, dtype, weighted):
    sim = particles(dtype)
    bins = Bin1D("x", 0, 1, 3)
    grid = bins(sim)
    kernel = native.bin_percentile_indexed
    calls = []

    def checked(values, offsets, q, weights, rows):
        assert np.shares_memory(values, sim["vel"])
        assert offsets is grid.model.bin_indptr and rows is grid.model.bin_data
        if weighted:
            assert np.shares_memory(weights, sim["mass"])
        result = kernel(values, offsets, q, weights, rows)
        calls.append(result)
        return result

    monkeypatch.setattr(native, "bin_percentile_indexed", checked)
    weight = "mass" if weighted else None
    actual = grid.stat("vz", "p28.5", weight=weight)
    assert len(calls) == 1 and np.shares_memory(actual, calls[0])
    monkeypatch.delattr(native, "bin_percentile_indexed")
    expected = bins(sim).stat("vz", "p28.5", weight=weight)
    assert actual.units == expected.units
    np.testing.assert_array_equal(actual, expected)


def test_indexed_percentile_checks_views_and_repeated_rows(native):
    kernel = native.bin_percentile_indexed
    x = np.arange(17, dtype=np.float32)[::-2]
    w = np.broadcast_to(1.0, len(x))
    rows = np.array([1, 4, 1, 0], dtype=np.intp)[::-1]
    ptr = np.array([4, 1, 1, 0], dtype=np.intp)[::-1]
    for column in (x, rows, ptr):
        column.flags.writeable = False
    expected = native.bin_percentile(x[rows].astype(float), ptr, 28.5, w[rows])
    np.testing.assert_array_equal(kernel(x, ptr, 28.5, w, rows), expected)
    for bad in (-1, len(x)):
        with pytest.raises(ValueError):
            kernel(x, ptr, 28.5, w, np.array([3, 4, 0, bad], dtype=np.intp))
    with pytest.raises(ValueError):
        kernel(x, ptr, 28.5, w[:-1], rows)
    with pytest.raises(ValueError):
        kernel(x, ptr, 28.5, w, rows[:-1])
    with pytest.raises(ValueError):
        kernel(x, ptr, 28.5, w, rows[:, None])
    with pytest.raises(TypeError):
        kernel(x.astype(np.int32), ptr, 28.5, w, rows)
    assert kernel(np.array([-0.0], dtype=np.float32), ptr[[0, 1]], 50, None, rows[:1]) is None


def test_public_bins_array_keeps_its_own_copy():
    sim = particles()
    grid = Bin1D("x", 0, 1, 3)(sim)
    values = np.arange(3.0)
    copied = BinsArray(grid, values)
    assert not np.shares_memory(copied, values)
    np.testing.assert_array_equal(copied, values)


@pytest.mark.parametrize("sigma", [0.0, 0.13])
def test_ppv_borrows_single_precision_columns(native, monkeypatch, sigma):
    sim = particles()
    bins = Bin1D("x", 0, 1, 3) @ Bin1D("y", 0, 1, 3)
    calc = PPVCube(bins, [-1, 0, 1, 2, 3], instrumental_sigma=sigma)
    kernel = native.ppv_broaden_columns
    calls = []

    def checked(edges, velocity, widths, weights, *remaining):
        assert np.shares_memory(velocity, sim["vel"])
        assert np.shares_memory(weights, sim["mass"])
        assert not velocity.flags.writeable and not weights.flags.writeable
        calls.append(kernel(edges, velocity, widths, weights, *remaining))
        return calls[-1]

    monkeypatch.setattr(native, "ppv_broaden_columns", checked)
    actual = calc(sim)["cube"]
    assert len(calls) == 1 and np.shares_memory(actual, calls[0])
    monkeypatch.delattr(native, "ppv_broaden_columns")
    expected = calc(sim)["cube"]
    assert actual.units == expected.units
    np.testing.assert_array_equal(actual, expected)


def test_ppv_preserves_double_systemic_subtraction_and_mass_units(native, monkeypatch):
    sim = particles()
    sim["mass"].units = "1.0123456789 Msol"
    bins = Bin1D("x", 0, 1, 3) @ Bin1D("y", 0, 1, 3)
    calc = PPVCube(bins, [-1, 0, 1, 2, 3], instrumental_sigma=0.31, systemic_velocity=0.332987)
    actual = calc(sim)["cube"]
    monkeypatch.delattr(native, "ppv_broaden_columns")
    monkeypatch.delattr(native, "ppv_broaden")
    expected = calc(sim)["cube"]
    assert actual.units == expected.units
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("periodic", [False, True])
def test_deposition_borrows_single_precision_and_replays_cic_in_double(native, monkeypatch, periodic):
    sim = particles()
    bins = Bin1D("x", 0, 1, 3) @ Bin1D("y", 0, 1, 3)
    calc = ParticleDeposit(bins, "vel", method="sph", weight_field="mass", periodic=periodic)
    kernel = native.sph_deposit
    calls = []

    def checked(columns, h, edges, measure, wrap, field, weights, *remaining):
        for col in columns:
            assert np.shares_memory(col, sim["pos"])
        assert np.shares_memory(h, sim["smooth"])
        assert np.shares_memory(field, sim["vel"])
        assert np.shares_memory(weights, sim["mass"])
        calls.append(kernel(columns, h, edges, measure, wrap, field, weights, *remaining))
        return calls[-1]

    monkeypatch.setattr(native, "sph_deposit", checked)
    actual = calc(sim)
    assert len(calls) == 1 and len(calls[0][2]) > 0
    assert np.shares_memory(actual["weight"], calls[0][1])
    monkeypatch.setattr(native, "sph_deposit", kernel)
    reference = particles()
    for key in ("pos", "vel", "mass", "smooth"):
        data = reference[key].astype(float)
        del reference[key]
        reference[key] = data
    expected = calc(reference)
    for key in ("values", "weight"):
        assert actual[key].units == expected[key].units
        np.testing.assert_array_equal(actual[key], expected[key])


def test_deposition_fallback_retains_double_precision_geometry(native, monkeypatch):
    sim = particles()
    bins = Bin1D("x", 0, 1, 3) @ Bin1D("y", 0, 1, 3) @ Bin1D("z", 0, 1, 3)
    calc = ParticleDeposit(bins, "vel", method="sph", weight_field="mass", periodic=True)
    monkeypatch.setattr(_deposition, "_native_deposition", lambda: None)
    actual = calc(sim)
    monkeypatch.delattr(native, "sph_deposit_float32")
    expected = calc(sim)
    for key in ("values", "weight"):
        np.testing.assert_array_equal(actual[key], expected[key])


def test_projection_batches_share_final_output_buffers(native, monkeypatch):
    grid = {"axes": tuple("xyz"), "edges": (np.arange(9.0),) * 3, "values": np.arange(512.0).reshape(8, 8, 8)}
    kernel = native.grid_projection
    batches = []

    def checked(*args):
        batch = kernel(*args)
        batches.append(batch)
        return batch

    def project():
        return grid_rays.off_axis_projection(grid, [4.0] * 3, [1, 2, 3], 3.0, 5.0, (3, 4))

    expected = project()
    monkeypatch.setattr(grid_rays, "_RAY_BATCH_SIZE", 5)
    monkeypatch.setattr(native, "grid_projection", checked)
    actual = project()
    assert len(batches) == 3
    for batch in batches:
        for key, column in batch.items():
            assert np.shares_memory(column, actual[key])
            np.testing.assert_array_equal(actual[key], expected[key])
    monkeypatch.delattr(native, "grid_projection_into")
    legacy = project()
    for key in batches[0]:
        np.testing.assert_array_equal(legacy[key], expected[key])


def test_projection_validates_all_output_buffers_before_writing(native):
    edges = tuple(np.arange(3.0) for _ in range(3))
    data = np.ones((2, 2, 2))
    weight = np.full_like(data, 2.0)
    start, end = np.zeros((3, 3)), np.ones((3, 3))
    args = (edges, (0, 1, 2), (True,) * 3, False, data, weight, start, end)
    output = {key: np.full(3, -7.0) for key in native.grid_projection(*args)}
    before = [a.copy() for a in (*edges, data, weight, start, end)]
    for bad in (
        edges[1],
        start[2],
        end[1],
        data.ravel()[1:4],
        weight.ravel()[-3:],
        output["integral"],
        np.broadcast_to(7.0, 3),
        np.empty(3, dtype=np.float32),
        np.empty(2),
        np.empty(6)[::2],
        np.ndarray(3, dtype=np.float64, buffer=bytearray(25), offset=1),
    ):
        with pytest.raises(ValueError):
            native.grid_projection(*args, 1.0, {**output, "peak_depth": bad})
        for a, original in zip((*edges, data, weight, start, end), before, strict=True):
            np.testing.assert_array_equal(a, original)
        for column in output.values():
            np.testing.assert_array_equal(column, -7.0)
