"""Numerical contract of conservative SPH grid assignments."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray
from pynbody.sph.kernels import CubicSplineKernel

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins._measurements import _deposition as deposit
from pynbodyext.properties import ParticleDeposit


@pytest.fixture
def kernel():
    require_native()
    return deposit._native_deposition()


@pytest.mark.parametrize("axes", ["yx", "zxy"])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_nonuniform_deposit_matches_tree_and_borrows_particle_columns(monkeypatch, kernel, axes, periodic, weighted):
    rng = np.random.default_rng(1025)
    gas = pynbody.new(gas=260)
    gas["pos"] = SimArray(rng.uniform(-2, 4, (len(gas), 3)), "kpc")
    gas["pos"][:4] = [[0.5, 0.5, 0.5], [1, 1, 1], [2, 2, 2], [-1, 0, 1]]
    gas["mass"] = SimArray(rng.random(len(gas)), "Msol")
    gas["mass"][::11] = 0
    gas["vel"] = SimArray(rng.normal(size=(len(gas), 3)), "km s^-1")
    gas["smooth"] = SimArray(rng.choice([1e-5, 0.13, 0.51, 3.25], len(gas)), "kpc")
    orig = {k: np.array(gas[k]) for k in ("pos", "smooth", "mass", "vel")}
    bins = Bin1D(axes[0], edges=[-1, -0.6, 0, 0.8, 1, 2], include_rightmost=False)
    for axis in axes[1:]:
        bins = bins @ Bin1D(axis, edges=[-0.5, 0.2, 1.5, 2])
    calc = ParticleDeposit(
        bins, "vel" if weighted else "mass", method="sph", periodic=periodic, weight_field="mass" if weighted else None
    )
    monkeypatch.setattr(deposit, "_native_deposition", lambda: None)
    expected = calc(gas)
    calls = []

    def checked(columns, smooth, edges, measure, wrap, field, weights, projected, group):
        for col in columns:
            assert np.shares_memory(col, np.asarray(gas["pos"]))
        assert np.shares_memory(smooth, np.asarray(gas["smooth"]))
        assert np.shares_memory(field, np.asarray(gas["vel" if weighted else "mass"]))
        if weighted:
            assert np.shares_memory(weights, np.asarray(gas["mass"]))
        if len(axes) == 2:
            np.testing.assert_array_equal(projected, CubicSplineKernel().projection().get_samples())
        else:
            assert projected is None
        result = kernel(columns, smooth, edges, measure, wrap, field, weights, projected, group)
        assert result is not None
        calls.append(result)
        return result

    def unexpected(*args, **kwargs):
        pytest.fail("A regular or rectilinear grid should not require the tree of all cell centres")

    monkeypatch.setattr(deposit, "_native_deposition", lambda: checked)
    monkeypatch.setattr(deposit, "_sph_stencil", unexpected)
    actual = calc(gas)
    assert len(calls) == 1
    assert np.shares_memory(actual["weight" if weighted else "values"], calls[0][1 if weighted else 0])
    for key in ("cell_measure", "values", "weight" if weighted else "density"):
        assert actual[key].units == expected[key].units
        np.testing.assert_allclose(actual[key], expected[key], rtol=2e-13, atol=2e-14, err_msg=key)
    for name, before in orig.items():
        np.testing.assert_array_equal(gas[name], before)


def test_cic_after_resolved_and_periodic_singletons(monkeypatch, kernel):
    gas = pynbody.new(gas=6)
    gas["pos"] = SimArray([[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.5, 0.5]] * 2, "kpc")
    gas["mass"] = SimArray([1, 2, 3, 4, 5, 6], "Msol")
    gas["smooth"] = SimArray([0.01, 0.01, 0.125, 2.0, 3.0, 0.1], "kpc")
    bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1]) @ Bin1D("z", edges=[0, 1])
    calc = ParticleDeposit(bins, method="sph", periodic=True)
    calls = []

    def checked(*args):
        result = kernel(*args)
        calls.append(result[2])
        return result

    monkeypatch.setattr(deposit, "_native_deposition", lambda: checked)
    actual = calc(gas)
    np.testing.assert_array_equal(calls[0], [0, 2, 5])
    monkeypatch.setattr(deposit, "_native_deposition", lambda: None)
    expected = calc(gas)
    np.testing.assert_allclose(actual["values"], expected["values"], rtol=1e-14)
    assert actual["values"].sum() == pytest.approx(21)


def test_native_rejects_inconsistent_shapes_and_invalid_geometry(kernel):
    x = np.ones(2)
    args = ((x, x, x), x, (np.arange(3.0),) * 3, np.ones((2, 2, 2)), False, x, None, None, None)
    for i, invalid in (
        (0, (x, x, x[:1])),
        (1, -x),
        (2, (x,) * 3),
        (3, np.ones((3, 2, 2))),
        (5, x[:1]),
        (6, x[:1]),
        (7, x),
        (8, np.zeros(3, dtype=np.intp)),
    ):
        with pytest.raises(ValueError):
            kernel(*args[:i], invalid, *args[i + 1 :])


@pytest.mark.parametrize("ndim", [2, 3])
def test_kernel_boundaries_and_negative_strides(kernel, ndim):
    table = np.asarray(CubicSplineKernel().projection().get_samples(), dtype=float) if ndim == 2 else None
    q = np.array([0.0, 1.0, 2.0])
    if table is not None:
        q = np.r_[q, np.sqrt(4.0 * np.arange(1, len(table), 9) / len(table))]
    x = np.r_[q, np.nextafter(q, -np.inf), np.nextafter(q, np.inf)][::-1]
    n = len(x)
    columns = (x,) + (np.zeros(n),) * (ndim - 1)
    edges = (np.arange(4.0) - 0.5,) + (np.array([-0.5, 0.5]),) * (ndim - 1)
    measure = np.ones((3,) + (1,) * (ndim - 1))
    h = np.broadcast_to(1.0, (n,))
    # One independent output channel per particle exposes even tiny wings.
    values = np.eye(n)[::-1, ::-1]
    values.flags.writeable = x.flags.writeable = False
    actual, norm, missing = kernel(columns, h, edges, measure, False, values, None, table, None)
    assert not len(missing)
    pairs = deposit._sph_stencil(np.column_stack(columns), h, edges, measure, False)
    expected, reference_norm = deposit._accumulate(values, pairs, 3, None)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)
    np.testing.assert_allclose(norm, reference_norm, rtol=2e-14, atol=0)


def test_signed_cancellation_replays_the_tree(monkeypatch, kernel):
    gas = pynbody.new(gas=2)
    gas["pos"] = SimArray(
        [
            [0.18433798742847973, 0.014894916760232246, 0.47113322889046083],
            [0.7282433281832617, 0.9186004917735433, 0.625534005735464],
        ],
        "kpc",
    )
    gas["smooth"] = SimArray([1.1502735435285614, 1.1188141506562648], "kpc")
    gas["signed"] = SimArray([1e20, -2.2844537606071963e20], "Msol")
    bins = Bin1D("x", 0, 1, 2) @ Bin1D("y", 0, 1, 2) @ Bin1D("z", 0, 1, 2)
    calc = ParticleDeposit(bins, "signed", method="sph")
    calls = []

    def checked(*args):
        result = kernel(*args)
        calls.append(result is None)
        return result

    monkeypatch.setattr(deposit, "_native_deposition", lambda: checked)
    actual = calc(gas)
    assert calls == [True]
    monkeypatch.setattr(deposit, "_native_deposition", lambda: None)
    np.testing.assert_array_equal(actual["values"], calc(gas)["values"])


def test_unrepresentable_normalization_is_not_a_cic_miss(kernel):
    point = np.zeros(1)
    edges = (np.array([-0.5, 0.5]),) * 3
    tiny = np.nextafter(0.0, 1.0)
    for volume, h in ((tiny, 1.0), (1.0, 1e-130), (1.0, 1e130)):
        result = kernel((point,) * 3, np.array([h]), edges, np.full((1, 1, 1), volume), False, point, None, None, None)
        assert result is None
