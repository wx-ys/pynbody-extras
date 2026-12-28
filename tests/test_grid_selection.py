"""Projection of named queries and scalar calculators on one measured grid."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline, ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParamSum, SpinProfile
from pynbodyext.transforms import ShiftPosTo


@pytest.fixture
def stars():
    s = pynbody.new(star=3)
    s["pos"].units, s["vel"].units = "kpc", "km s^-1"
    s["x"][:] = [0.25, 0.75, 1.25]
    s["vy"][:] = [1, 1, -1]
    s["mass"] = SimArray([1.0, 3.0, 7.0], "Msol")
    return s


def replay(node):
    result = CalculatorBase.from_key(node.signature_key)
    assert node.signature_key == result.signature_key
    return result


def saved(value):
    codec = ValueCodec(portable_only=True)
    return codec.decode(codec.encode(value))


def test_named_selection_has_original_queries_after_replay_and_storage(stars):
    r = Bin1D("rxy", edges=[0, 1, 2, 3])
    q = r.queries.spin(reference=(0, 0, -1)).retrograde_fraction
    c = ParamSum("mass")
    job = r.select("count", amount="mass.sum", reverse=q, custom=c)
    for data in (r(stars).select("count", amount="mass.sum", reverse=q, custom=c), saved(replay(job)(stars))):
        assert set(data.keys()) == {"count", "amount", "reverse", "custom"}
        assert data["amount"] is data["mass.sum"]
        assert data[q] is data["reverse"]
        assert data[c] is data["custom"]
        assert not data["custom"].flags.writeable
        np.testing.assert_allclose(data[q], [1, 0, np.nan])
        np.testing.assert_allclose(data["custom"].in_units("Msol"), [4, 7, np.nan])
        with pytest.raises(KeyError):
            data[ParamSum("x")]
        assert data.select(light="amount")["mass.sum"].tolist()[:2] == [4, 7]
    assert r.select(custom=c).signature_key != r.select(other=c).signature_key
    assert r.select(custom=c).signature_key != r.select(custom=ParamSum("x")).signature_key


def test_calc_is_first_class_column(stars):
    r = Bin1D("x", edges=[0, 1, 2, 3])
    c = ParamSum("mass")
    np.testing.assert_allclose(replay(r[c])(stars), [4, 7, np.nan])
    np.testing.assert_allclose(replay(r.select(c))(stars)[c], [4, 7, np.nan])
    np.testing.assert_allclose(saved(r.with_active([c])(stars))[c], [4, 7, np.nan])
    assert (r @ Bin1D("y", edges=[-1, 1]))[c](stars).shape == (3, 1)


def test_per_bin_shares_the_calculation_and_distinguishes_fill(stars, monkeypatch):
    from pynbodyext.calculate import per_bin

    r = Bin1D("x", edges=[0, 1, 2, 3])
    c = ParamSum("mass")
    key = per_bin(c, unit="kg", empty=-1)
    calls = []
    original = ParamSum.calculate

    def count(self, sim, params=None):
        calls.append(len(sim))
        return original(self, sim, params)

    monkeypatch.setattr(ParamSum, "calculate", count)
    job = replay(r.select(raw=c, scaled=key))
    out = saved(job(stars))
    assert calls == [2, 1]
    assert np.isnan(out["raw"][-1])
    assert out["scaled"][-1] == -1
    np.testing.assert_allclose(out[key].in_units("Msol")[:2], [4, 7])
    np.testing.assert_allclose(r(stars)[key], out[key])
    with pytest.raises(KeyError):
        out[per_bin(c, unit="kg", empty=0)]


def test_per_bin_units_shape_and_empty_contracts(stars):
    from pynbodyext.calculate import per_bin

    r = Bin1D("x", edges=[5, 6, 7])
    req = per_bin(ParamSum("mass"), unit="Msol", empty=0)
    np.testing.assert_array_equal(replay(r[req])(stars).in_units("kg"), [0, 0])
    with pytest.raises((ValueError, TypeError), match="unit"):
        Bin1D("x", edges=[0, 1])[per_bin(ParamSum("mass"), unit="kpc")](stars)
    with pytest.raises(TypeError, match="scalar"):
        Bin1D("x", edges=[0, 1]).select(bad=SpinProfile((0, 0, 1)))(stars)
    with pytest.raises(TypeError):
        r.select(bad=FamilyFilter("star"))
    with pytest.raises(TypeError):
        r.select(bad=lambda sub: 1.0)
    with pytest.raises((ValueError, TypeError)):
        per_bin(ParamSum("mass"), empty=np.inf)


def test_prevent_ambiguous_selection(stars):
    r = Bin1D("x", edges=[0, 1, 2])
    for plan in (r, r(stars)):
        with pytest.raises(ValueError):
            plan.select("count", "count")
        with pytest.raises(ValueError):
            plan.select(count="mass.sum")
        with pytest.raises(ValueError):
            plan.select(**{"": "count"})


def test_per_bin_selection_uses_parent_frame_once(stars):
    x = Bin1D("x", edges=[-1, 0, 1])
    shift = ShiftPosTo(np.array([1.0, 0.0, 0.0]))
    job = Pipeline({"data": x.select(total=ParamSum("x"))}).transform(shift)
    out = replay(job)(stars)["data"]
    np.testing.assert_allclose(out["total"], [-1.0, 0.25])
    np.testing.assert_array_equal(stars["x"], [0.25, 0.75, 1.25])


def test_profile_operations_see_original_columns(stars):
    r = Bin1D("rxy", edges=[0, 1, 2])
    plan = r.select(amplitude="A2", orientation="angle2")
    product = saved(replay(plan)(stars))
    assert product.profile.bar().method == "peak_ring"
    assert product["amplitude"] is product["A2"]


def test_live_and_eager_configured_calculator_survives_archiving(stars):
    from pynbodyext.calculate import per_bin

    r = Bin1D("x", edges=[0, 1, 2, 3])
    total = ParamSum("mass")
    scaled = per_bin(total, unit="kg", empty=-1)
    for g in (r(stars), replay(r.with_active([scaled]))(stars)):
        if not g.cache.num_cached:
            g[scaled]
        result = saved(g)
        assert result[scaled][-1] == -1
        assert np.isnan(result[total][-1])
        np.testing.assert_allclose(result[scaled].in_units("Msol")[:2], [4, 7])
        assert g[scaled] is g[scaled]
    assert r.with_active([scaled]).signature_key != r.with_active([total]).signature_key
