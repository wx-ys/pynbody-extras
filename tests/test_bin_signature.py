"""Eager bin measurements survive reversion without mixing coordinate frames."""

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import Bin1D, BinND, Pipeline, calculator_from_signature
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


def test_eager_fields_are_part_of_the_recipe_and_leave_lazy_keys_alone():
    axis = Bin1D("r", edges=[0, 2, 5])
    lazy = axis.to_signature()
    counts = axis.with_active(["count"])
    mass = counts.with_active(["mass.sum"])
    assert len({lazy.hash, counts.to_signature().hash, mass.to_signature().hash}) == 3
    assert axis.active == () and counts.active == ("count",)
    assert "active" not in lazy.payload["init"]
    assert mass.with_active([]).to_signature().hash == lazy.hash
    assert "mass.sum" in mass.to_signature().pretty()


def test_rebuilt_pipeline_measures_before_position_is_restored():
    sim = pynbody.new(dm=3)
    sim["x"][:] = [1.0, 2.0, 4.0]
    profile = Bin1D("x", vmin=-0.5, vmax=3.5, nbins=2).with_active(["x.sum"])
    pipeline = Pipeline({"profile": profile.transform(ShiftPosTo(np.array([1.0, 0.0, 0.0])))})
    rebuilt = calculator_from_signature(pipeline.signature_text())
    bins = rebuilt.run(sim).value["profile"]
    np.testing.assert_allclose(sim["x"], [1.0, 2.0, 4.0])
    np.testing.assert_allclose(bins["x.sum"], [1.0, 3.0])
    with pytest.raises(ValueError, match="frame"):
        bins["x.mean"]


def test_product_keeps_ordered_queries_once_across_axis_and_grid_composition():
    x, y, z = (Bin1D(field, edges=[0, 2, 5]) for field in "xyz")
    mass = ParamSum("mass")
    grid = (x @ y).with_active(["count"]) @ z.with_active([mass])
    expected = (x @ y @ z).with_active(["count", mass])
    direct = BinND((x.with_active(["count"]), y, z.with_active([mass])))
    for calc in (grid, direct, x.with_active(["count"]) @ (y @ z).with_active([mass])):
        assert calc.signature_text() == expected.signature_text()
        restored = calculator_from_signature(calc.signature_text())
        assert restored.active[0] == "count"
        assert restored.active[1].signature() == mass.signature()
        assert restored.signature() == expected.signature()
        assert restored.with_active([]).signature() == (x @ y @ z).signature()
        assert restored.signature_text().count("ParamSum") == 1


def test_unrebuildable_eager_queries_do_not_claim_durable_identity():
    profile = Bin1D("r", edges=[0, 1]).with_active([lambda sub: len(sub)])
    signature = profile.to_signature()
    assert not signature.stable and not signature.constructible
    with pytest.raises(ValueError, match="active"):
        calculator_from_signature(signature.to_json())


def test_eager_queries_reuse_nan_fill_without_repeating_the_measurement():
    calls = []

    def count(sub):
        calls.append(len(sub))
        return len(sub)

    sim = pynbody.new(dm=2)
    sim["x"][:] = [0.5, 2.5]
    bins = Bin1D("x", edges=[0, 1, 2, 3]).with_active([count])(sim)
    first = bins[count]
    assert bins.queries.apply(count, empty=float("nan")) is first
    assert calls == [1, 1]
    np.testing.assert_allclose(first, [1, np.nan, 1])


def test_explicit_empty_fill_is_used_and_distinct_from_nan():
    sim = pynbody.new(dm=2)
    sim["x"][:] = [0.5, 2.5]
    bins = Bin1D("x", edges=[0, 1, 2, 3])(sim)
    np.testing.assert_allclose(bins.queries.apply(len, empty=0.0), [1, 0, 1])
    np.testing.assert_allclose(bins[len], [1, np.nan, 1])
    outside = Bin1D("x", edges=[4, 5, 6])(sim)
    np.testing.assert_allclose(outside.queries.apply(len, empty=-1.0), [-1, -1])


def test_active_constructor_normalizes_sequences_like_with_active():
    axis = Bin1D("r", edges=[0, 1])
    expected = axis.with_active(["count"])
    for keys in ("count", ["count"], ("count",)):
        direct = Bin1D("r", edges=[0, 1], active=keys)
        assert direct.active == expected.active
        assert direct.signature_key == expected.signature_key
        assert BinND([axis], active=keys).signature_key == BinND((expected,)).signature_key
