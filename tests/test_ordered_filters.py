"""A Boolean mask can depend on the frame left by its first operand."""

import numpy as np
import pynbody
import pytest
from store_helpers import version_store as version_store

from pynbodyext.calculate import CalculatorBase, Pipeline, SignatureCatalog
from pynbodyext.calculate.nodes.recipes import rebuild_recipe
from pynbodyext.calculate.result.signature import CalculatorSignature, calculator_from_signature
from pynbodyext.calculate.store import InMemoryResultStore, ResultRecord
from pynbodyext.filters import BandPass, FamilyFilter, HighPass, LowPass, Sphere
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


def snapshot():
    sim = pynbody.new(star=3)
    sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    sim["pos"][:, 0] = [1.0, 2.0, 4.0]
    sim["mass"][:] = [2.0, 3.0, 5.0]
    return sim


def measurement(kind, shift_first, *, revert=False):
    small = Sphere(1.5)
    shifted = Sphere(0.4 if kind == "or" else 20.0).transform(ShiftPosTo(np.array([1.0, 0.0, 0.0])), revert=revert)
    if kind == "nested":
        shifted = ~~(shifted & FamilyFilter("star"))
    left, right = (shifted, small) if shift_first else (small, shifted)
    return ParamSum("mass").filter(left | right if kind == "or" else left & right)


@pytest.mark.parametrize("kind", ["and", "or", "nested"])
@pytest.mark.parametrize("shift_first", [False, True])
def test_order_survives_catalog_key_and_signature(kind, shift_first):
    calc = measurement(kind, shift_first)
    catalog = SignatureCatalog()
    key = catalog.add(calc)
    assert key != catalog.add(measurement(kind, not shift_first))
    for recipe in (
        calc,
        calculator_from_signature(calc.to_signature().to_json()),
        CalculatorBase.from_key(calc.signature_key),
        SignatureCatalog.from_json(catalog.to_json()).calculator(key),
    ):
        sim = snapshot()
        result = recipe.run(sim)
        (origin,) = result.selection_observations.origins
        assert origin.indices == ((0, 1) if shift_first else (0,))
        assert float(result.value.in_units("Msol")) == (5 if shift_first else 2)
        np.testing.assert_array_equal(sim["x"], [0, 1, 3])
        (small,) = (p for p in origin.parameters if p.path[-1] == "radius" and p.value == 1.5)
        assert small.path == ("right" if shift_first else "left", "radius")


@pytest.mark.parametrize("shift_first", [False, True])
def test_both_pipeline_branches_execute_in_the_current_frame(shift_first):
    pipeline = Pipeline({"first": measurement("and", shift_first), "second": measurement("and", not shift_first)})
    for recipe in (pipeline, CalculatorBase.from_key(pipeline.signature_key)):
        sim = snapshot()
        # The second branch sees the shift retained by the first branch.
        assert recipe(sim) == {"first": 5 if shift_first else 2, "second": 5}
        np.testing.assert_array_equal(sim["x"], [-1, 0, 2])


@pytest.mark.parametrize("shift_first", [False, True])
def test_opposite_orders_never_share_a_receipt(store, shift_first):
    kwargs = {"store": store, "sim_identity": lambda sim: ("stars", 1)}
    for order in (shift_first, not shift_first):
        calc = measurement("and", order)
        expected = 5 if order else 2
        initial = calc.run(snapshot(), **kwargs)
        assert not initial.from_store and float(initial.value) == expected
        hit = calc.run(snapshot(), **kwargs)
        assert hit.from_store and hit.store_ref == initial.store_ref and float(hit.value) == expected
        refreshed = calc.run(snapshot(), reuse=False, **kwargs)
        assert (
            not refreshed.from_store and refreshed.store_ref != initial.store_ref and float(refreshed.value) == expected
        )
        pinned = store.fetch(initial.store_ref)
        assert float(pinned.value) == float(pinned.calculator(snapshot())) == expected


def test_ambiguous_legacy_pin_is_readable_without_authorizing_reuse():
    # Prior sorting encoded the shifted sphere first, even for a measurement made in the other order.
    payload = measurement("and", True).to_signature().as_dict()["payload"]
    payload["scope"]["filter"].pop("order_version", None)
    old = CalculatorSignature(payload=payload)
    store = InMemoryResultStore()
    pin = store._put(
        ResultRecord(
            sim_signature=("stars", 1),
            calculator_signature_hash=old.hash,
            calculator_signature_text=old.to_json(),
            value=store.codec.encode_result(measurement("and", False)(snapshot())),
        )
    )
    for order in (True, False):
        fresh = measurement("and", order).run(snapshot(), store=store, sim_identity=lambda sim: pin.sim_signature)
        assert not fresh.from_store and fresh.store_ref.cache_key != pin.cache_key
        assert float(fresh.value) == (5 if order else 2)
    with pytest.warns(UserWarning, match="original operand order"):
        assert float(store.fetch(pin).value) == 2
    with pytest.warns(UserWarning, match="original operand order"), pytest.raises(ValueError, match="identity"):
        rebuild_recipe(old.as_dict(full=True))


@pytest.mark.parametrize("version", [True, 1.0, "1", None, 0, 2])
def test_filter_order_version_requires_a_supported_integer(version):
    payload = measurement("and", True).to_signature().as_dict()["payload"]
    payload["scope"]["filter"]["order_version"] = version
    with pytest.raises(ValueError, match="order_version"):
        calculator_from_signature(CalculatorSignature(payload=payload))


def test_negation_has_no_operand_order_version():
    payload = (~Sphere(1.5)).to_signature().as_dict()["payload"]
    payload["order_version"] = 1
    with pytest.raises(ValueError, match="order_version"):
        calculator_from_signature(CalculatorSignature(payload=payload))


def test_ordinary_masks_keep_their_existing_keys_and_reuse():
    star, sphere = FamilyFilter("star"), Sphere(1.5)
    assert (sphere & star).to_signature().hash == "aa012c5718f630c3daf35b7d108b5088a029bf8dddbfa14983f4e0b9f840eb92"
    assert (sphere | star).to_signature().hash == "6573439613d7a55cf485054f712ffa027cd349e2d703b14eaeeb1a11e5393688"
    store = InMemoryResultStore()
    sim = snapshot()
    for left, right in ((star, sphere), (HighPass("mass", 1), LowPass("mass", 4)), (star, BandPass("mass", 1, 4))):
        assert (left | right).to_signature().hash == (right | left).to_signature().hash
        first = ParamSum("mass").filter(left & right).run(sim, store=store)
        second = ParamSum("mass").filter(right & left).run(sim, store=store)
        assert second.from_store and second.store_ref == first.store_ref


def test_unknown_predicates_and_dynamic_parameters_preserve_order():
    class ProjectSphere(Sphere):
        pass

    star = FamilyFilter("star")
    for other in (ProjectSphere(1.5), Sphere(ParamSum("x"))):
        assert (star & other).to_signature().hash != (other & star).to_signature().hash
        assert (star | other).to_signature().hash != (other | star).to_signature().hash
    for order in (True, False):
        sim = snapshot()
        assert float(measurement("and", order, revert=True)(sim)) == 2
        np.testing.assert_array_equal(sim["x"], [1, 2, 4])
