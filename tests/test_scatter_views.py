"""SPH pair construction borrows the selected particle columns for each slab."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins._sph import scatter as _sph_scatter


@pytest.fixture
def builder():
    require_native()
    from pynbodyext import _native

    return _native.scatter_pairs


def test_float32_kernel_samples_are_shared_by_all_slabs():
    samples = np.linspace(0.0, 1.0, 100, dtype=np.float32)[::-1]

    class Kernel:
        def get_samples(self):
            return samples

    assert np.shares_memory(_sph_scatter.kernel_table(Kernel()), samples)


@pytest.mark.parametrize("weighted", [False, True])
def test_unshifted_slabs_borrow_projected_coordinates_and_scalar_fields(monkeypatch, builder, weighted):
    sim = pynbody.new(dm=4)
    sim["pos"] = SimArray([[0.5, 1, 1.5], [0.5, 2, 1.5], [33.5, 3, 0.5], [33.5, 4, 0.5]], "kpc")
    sim["smooth"] = SimArray(np.full(4, 0.4), "kpc")
    sim["mass"] = SimArray([1.0, 3.0, 3.0, 1.0], "Msol")
    sim["vz"] = SimArray([1.0, 3.0, 5.0, 9.0], "km s^-1")
    view = (Bin1D("z", 0, 2, 2) @ Bin1D("x", 0, 35, 35))(sim).sph_render
    plan = view._layout()
    calls = []

    def record(position, smoothing, support, value, extra, *rest):
        assert np.shares_memory(position, plan["position"])
        np.testing.assert_array_equal(position, plan["position"][:, ::2])
        assert np.shares_memory(smoothing, plan["smooth"])
        assert np.shares_memory(value, sim["vz"])
        if weighted:
            assert np.shares_memory(extra, sim["mass"])
        else:
            assert extra.strides == (0,)
        calls.append(rest[-3:-1])
        return builder(position, smoothing, support, value, extra, *rest)

    monkeypatch.setattr(_sph_scatter, "native_pair_builder", lambda: record)
    result = view["vz.disp@mass" if weighted else "vz.disp"]
    assert calls == [(0, 32), (32, 35)]
    assert result.units == sim["vz"].units
    expected = np.full((2, 35), np.nan)
    expected[1, 0], expected[0, 33] = np.array([1, 2]) * (np.sqrt(3) / 2 if weighted else 1)
    np.testing.assert_allclose(np.asarray(result), expected)


def test_single_periodic_shift_never_changes_the_snapshot():
    sim = pynbody.new(dm=2)
    sim["pos"] = SimArray(np.full((2, 3), [4.5, 0.5, 1.0]), "kpc")
    sim["smooth"] = SimArray(np.full(2, 0.3), "kpc")
    sim["vz"] = SimArray([1.0, 3.0], "km s^-1")
    sim.properties["boxsize"] = 4.0
    before = np.array(sim["pos"])
    view = (Bin1D("x", 0, 2, 2) @ Bin1D("y", 0, 2, 2))(sim).sph_render
    assert view["vz.disp"][0, 0] == pytest.approx(1.0)
    np.testing.assert_array_equal(np.asarray(sim["pos"]), before)


def test_native_scatter_borrows_single_precision_fields_only_without_transforms(monkeypatch, builder):
    sim = pynbody.new(dm=3)
    sim["pos"] = SimArray(np.full((3, 3), 0.5), "kpc")
    sim["smooth"] = SimArray(np.full(3, 0.3), "kpc")
    sim["signal"] = SimArray(np.array([1e8, 1e8 + 8, 1e8 + 24], dtype=np.float32), "km s^-1")
    sim["particlew"] = SimArray(np.array([1, 2, 3], dtype=np.float32), "Msol")
    bins = (Bin1D("x", 0, 2, 2) @ Bin1D("y", 0, 2, 2))(sim)
    view = bins.sph_render
    calls = []

    def record(pos, smooth, support, value, extra, *rest):
        assert pos.dtype == smooth.dtype == support.dtype == np.float64
        calls.append((value.dtype, extra.dtype))
        if len(calls) == 1:
            assert np.shares_memory(value, sim["signal"])
            assert np.shares_memory(extra, sim["particlew"])
        return builder(pos, smooth, support, value, extra, *rest)

    monkeypatch.setattr(_sph_scatter, "native_pair_builder", lambda: record)
    result = view["signal.disp@particlew"]
    np.testing.assert_array_equal(result, view["signal.abs.disp@particlew"])
    assert calls == [(np.float32, np.float32), (np.float64, np.float64)]
    monkeypatch.setattr(_sph_scatter, "native_pair_builder", lambda: None)
    from pynbodyext.calculate.bins import SphRender

    fallback = SphRender(bins)["signal.disp@particlew"]
    np.testing.assert_array_equal(result, fallback)
    assert result.units == sim["signal"].units


def _pairs(builder, *arrays):
    return builder(*arrays, 2, 0.25, [0.0, 0.0], [0.5, 0.5], [6, 8], [8, 1], 1, 5, 2)


@pytest.mark.parametrize("layout", ["strided", "unaligned", "float32", "mixed", "swapped"])
def test_pair_order_and_weights_match_contiguous_inputs(builder, layout):
    xyz = np.arange(18, dtype=float).reshape(6, 3) / 8
    inputs = [
        xyz[::-1, ::-2],
        np.broadcast_to(0.42, 6),
        np.broadcast_to(0.84, 6),
        xyz[::-1, 1],
        xyz[:, 2],
        np.linspace(0, 1, 101)[::-1],
    ]
    if layout == "unaligned":
        for i, data in enumerate(inputs):
            view = np.ndarray(data.shape, dtype=float, buffer=bytearray(data.nbytes + 1), offset=1)
            view[:] = data
            inputs[i] = view
    elif layout == "mixed":
        single = xyz.astype(np.float32)
        inputs[0] = single[::-1, ::-2]
        inputs[1] = np.broadcast_to(np.float32(0.42), 6)
        inputs[3] = single[::-1, 1]
        inputs[5] = np.arange(100, -1, -1, dtype=np.float32)[::2]
    elif layout != "strided":
        dtype = np.float32 if layout == "float32" else np.dtype(float).newbyteorder()
        inputs = [a.astype(dtype) for a in inputs]
    for a in inputs:
        a.setflags(write=False)
    copies = [np.array(a, dtype=float, order="C", copy=True) for a in inputs]
    expected = _pairs(builder, *copies)
    actual = _pairs(builder, *inputs)
    assert len(actual[0]) > 0
    for result, reference in zip(actual, expected, strict=True):
        assert result.tobytes() == reference.tobytes()
        assert result.flags.owndata
    for a, copy in zip(inputs, copies, strict=True):
        np.testing.assert_array_equal(a, copy)


@pytest.mark.parametrize("index", [1, 2, 3, 4])
def test_native_pair_fields_must_have_one_scalar_per_row(builder, index):
    inputs = [np.ones((3, 2)), *[np.ones(3) for _ in range(5)]]
    inputs[index] = np.ones((3, 2))
    with pytest.raises(ValueError, match="one entry per row"):
        _pairs(builder, *inputs)
