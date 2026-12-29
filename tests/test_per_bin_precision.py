"""Scalar projections must preserve exact identifiers and scale in floating precision."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, ConstantProperty, ValueCodec, per_bin
from pynbodyext.calculate.bins.columns import require_exact_integer_promotion
from pynbodyext.properties import SpinProfile


@pytest.fixture
def sim():
    stars = pynbody.new(star=2)
    stars["pos"].units = "kpc"
    stars["x"][:] = [0.25, 1.25]
    return stars


@pytest.mark.parametrize("identifier", [2**53 + 1, -(2**62 + 7), 2**63 + 9, 2**64 - 1])
def test_exact_integer_in_full_bins_and_explicit_integer_apply(sim, identifier):
    plan = Bin1D("x", edges=[0, 1, 2])
    calc = ConstantProperty(identifier)
    key = per_bin(calc, empty=0)
    for field in (plan(sim)[key], plan[key](sim), plan.select(ids=key)(sim)["ids"]):
        assert field.dtype.kind in "iu"
        assert field.tolist() == [identifier, identifier]

    sparse = Bin1D("x", edges=[0, 1, 2, 3])
    grid = sparse(sim)
    for field in (grid[key], sparse[key](sim), sparse.select(ids=key)(sim)["ids"], sparse.with_active([key])(sim)[key]):
        assert field.dtype.kind in "iu"
        assert field.tolist() == [identifier, identifier, 0]
    with pytest.raises(ValueError, match="integer"):
        grid[calc]
    with pytest.raises(ValueError, match="integer"):
        sparse[calc](sim)
    with pytest.raises(ValueError, match="integer"):
        grid[per_bin(calc, empty=0.0)]
    exact = grid.queries.apply(calc, empty=0)
    assert exact.dtype.kind in "iu"
    assert exact.tolist() == [identifier, identifier, 0]


@pytest.mark.parametrize(
    "source, target, exact, lost",
    [
        (np.uint64, np.float64, 2**64 - 2048, 2**64 - 1),
        (np.int64, np.float64, -(2**63), 2**63 - 1),
        (np.uint32, np.complex64, 2**32 - 256, 2**32 - 1),
        (np.int32, np.float16, -65504, -(2**31)),
        (np.int64, np.float16, 65504, -(2**63)),
    ],
)
def test_integer_promotion_rejects_out_of_range_values_before_casting_back(source, target, exact, lost):
    # An invalid float-to-integer cast can saturate to the input endpoint on some architectures.
    require_exact_integer_promotion(np.array([0, exact], dtype=source), target)
    with pytest.raises(ValueError, match="integer"):
        require_exact_integer_promotion(np.array([exact, lost], dtype=source), target)


def test_exact_integer_float_promotion_checks_actual_values(sim):
    grid = Bin1D("x", edges=[0, 1, 2, 3])(sim)
    np.testing.assert_array_equal(grid[ConstantProperty(2**62)], [2**62, 2**62, np.nan])
    with pytest.raises(ValueError, match="integer"):
        grid.queries.apply(lambda sub: np.array([2**53 + 1, 1], dtype=np.int64))
    with pytest.raises(ValueError, match="integer"):
        grid.queries.apply(lambda sub: np.ma.array([2**53 + 1, 1], mask=[False, True]))
    with pytest.raises(ValueError, match="integer"):
        grid.queries.apply(lambda sub: 0.5, empty=2**53 + 1)


def test_integer_fill_is_exact_in_identity_and_storage(sim):
    plan = Bin1D("x", edges=[5, 6, 7])
    calc = ConstantProperty(1)
    first = per_bin(calc, empty=2**53)
    second = per_bin(calc, empty=2**53 + 1)
    assert plan[first].signature_key != plan[second].signature_key
    job = plan.select(first=first, second=second)
    result = CalculatorBase.from_key(job.signature_key)(sim)
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(result))
    assert saved[first].tolist() == [2**53, 2**53]
    assert saved[second].tolist() == [2**53 + 1, 2**53 + 1]
    assert Bin1D("x", edges=[0, 2, 3])[second](sim).tolist() == [1, 2**53 + 1]


def test_projection_keys_keep_integer_and_signed_zero_fills_distinct(sim):
    plan = Bin1D("x", edges=[0, 1, 2, 3])
    calc = ConstantProperty(1)
    keys = [per_bin(calc, empty=fill) for fill in (0, 0.0, -0.0)]
    grid = plan(sim)
    codec = ValueCodec(portable_only=True)
    for key in keys:
        assert grid[key] is grid[key]
    replay = CalculatorBase.from_key(plan.with_active(keys).signature_key)(sim)
    for data in (grid, replay, codec.decode(codec.encode(grid)), codec.decode(codec.encode(replay))):
        assert data[keys[0]].dtype.kind in "iu"
        assert data[keys[1]].dtype.kind == "f"
        assert not np.signbit(data[keys[1]][-1])
        assert np.signbit(data[keys[2]][-1])
    assert grid.queries.apply(calc, empty=0).dtype.kind in "iu"
    assert not np.signbit(grid.queries.apply(calc, empty=0.0)[-1])
    assert np.signbit(grid.queries.apply(calc, empty=-0.0)[-1])


def test_mixed_sparse_integer_projections_share_one_measurement(sim, monkeypatch):
    plan = Bin1D("x", edges=[0, 1, 2, 3])
    calc = ConstantProperty(2**53 + 1)
    calls = []
    original = ConstantProperty.calculate

    def count(self, sim, params=None):
        calls.append(len(sim))
        return original(self, sim, params)

    monkeypatch.setattr(ConstantProperty, "calculate", count)
    first, second = (per_bin(calc, empty=i) for i in (0, -1))
    job = plan.select(ids=first, alternate=second)
    result = CalculatorBase.from_key(job.signature_key)(sim)
    assert result[first].tolist() == [2**53 + 1, 2**53 + 1, 0]
    assert result[second].tolist() == [2**53 + 1, 2**53 + 1, -1]
    assert calls == [1, 1]


def test_projection_promotes_before_conversion_and_never_rounds_integer_input(sim):
    plan = Bin1D("x", edges=[0, 1, 2])
    value = SimArray(np.float32(1e27), "kpc")
    result = plan[per_bin(ConstantProperty(value), unit="cm")](sim)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result.in_units("kpc"), float(value), rtol=1e-14)
    big = ConstantProperty(SimArray(np.int64(2**53 + 1), "kpc"))
    with pytest.raises(ValueError, match="integer"):
        plan[per_bin(big, unit="cm")](sim)
    assert int(plan[per_bin(big, unit="kpc", empty=0)](sim)[0]) == 2**53 + 1


def test_identical_scaled_units_do_not_recast_integer_values(sim):
    plan = Bin1D("x", edges=[0, 1, 2, 3])
    big = ConstantProperty(SimArray(np.int64(2**53 + 1), "49 kpc"))
    ids = plan[per_bin(big, unit="49 kpc", empty=0)](sim)
    assert ids.tolist() == [2**53 + 1, 2**53 + 1, 0]


def test_fill_never_replaces_undefined_occupied_values(sim):
    plan = Bin1D("x", edges=[0, 1, 2, 3])
    key = per_bin(ConstantProperty(np.nan), empty=0)
    np.testing.assert_allclose(plan[key](sim), [np.nan, np.nan, 0])


def test_object_products_rejected_and_numeric_arrays_supported(sim):
    sim["vel"].units, sim["mass"].units = "km s^-1", "Msol"
    sim["vy"][:], sim["mass"][:] = 1, 1
    grid = Bin1D("x", edges=[0, 1, 2])(sim)
    with pytest.raises(TypeError, match="scalar"):
        grid[SpinProfile((0, 0, 1))]
    vector = ConstantProperty(np.array([2, 3]))
    np.testing.assert_array_equal(grid.queries.apply(vector), [[2, 3], [2, 3]])
    with pytest.raises(TypeError, match="scalar"):
        grid[per_bin(vector)]
