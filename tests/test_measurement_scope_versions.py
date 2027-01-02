"""Execution identity for temporary measurement frames and their consumers."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_transform_entry_restore import particles
from test_transform_exit_safety import PickMeasurement

from pynbodyext.calculate import Bin1D, InMemoryResultStore, Pipeline, ResultRecord
from pynbodyext.calculate.result.signature import CalculatorSignature, calculator_from_signature
from pynbodyext.filters import Disc, Sphere
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


def test_auto_recomputes_a_leaked_frame_and_preserves_the_pinned_measurement():
    # Recorded at e28811a5. The second term saw the shifted positions too.
    legacy = CalculatorSignature.from_json(
        '{"payload":{"arithmetic_version":1,"node":"op_property","op_name":"add","operands":['
        '{"base":{"class":"pynbodyext.properties.ParamSum","init":{"parameter":"x"},"node":"dataclass"},'
        '"node":"scoped","scope":{"transforms":[{"class":"pynbodyext.transforms.ShiftPosTo",'
        '"init":{"mode":"com"},"node":"dataclass"}]}},'
        '{"class":"pynbodyext.properties.ParamSum","init":{"parameter":"x"},"node":"dataclass"}]}}'
    )
    assert legacy.hash == "1b08a940f7f2ba33c126677a58da88f9059c191210172b55c3b34505ed9122e2"
    sim = pynbody.new(gas=3)
    sim["pos"].units = "kpc"
    sim["pos"][:, 0] = [1, 2, 4]
    sim["mass"] = SimArray([1.0, 0.0, 0.0], "Msol")
    identity = ("sim", "leaked-frame")
    store = InMemoryResultStore()
    pinned = store._put(
        ResultRecord(
            sim_signature=identity,
            calculator_signature_hash=legacy.hash,
            calculator_signature_text=legacy.to_json(),
            value=store.codec.encode_result(SimArray(8.0, "kpc")),
        )
    )
    x = ParamSum("x")
    recipe = x.transform(ShiftPosTo("com")) + x
    current = recipe.to_signature()
    assert current.cache_key() != legacy.cache_key()
    assert calculator_from_signature(legacy).to_signature() == current
    fresh = recipe.run(sim, store=store, sim_identity=lambda _: identity)
    assert not fresh.from_store and fresh.store_ref.cache_key != pinned.cache_key
    assert float(fresh.value.in_units("kpc")) == 11
    hit = recipe.run(sim, store=store, sim_identity=lambda _: identity)
    assert hit.from_store and hit.store_ref == fresh.store_ref
    assert float(store.fetch(pinned).value.in_units("kpc")) == 8
    assert store.list_versions(pinned) == [pinned]


def test_branch_owning_a_bare_dependency_does_not_reuse_lossy_restoration():
    # The combined measurement owns a bare transform without a .transform() wrapper.
    shift = ShiftPosTo(np.array([74000.0, 0.0, 0.0]))
    query = PickMeasurement(source=shift & ParamSum("x"))
    aperture = ParamSum("mass").filter(Sphere("0.0015 kpc"))
    recipe = Pipeline({"probe": query, "mass": aperture})
    payload = recipe.to_signature().as_dict()["payload"]
    group = payload["outputs"][0]["value"]["init"]["source"]
    assert group.pop("measurement_scope_version") == 2
    legacy = CalculatorSignature(payload)
    identity = ("sim", "lossy-frame")
    store = InMemoryResultStore()
    pinned = store._put(
        ResultRecord(
            sim_signature=identity,
            calculator_signature_hash=legacy.hash,
            calculator_signature_text=legacy.to_json(),
            value=store.codec.encode_result({"probe": SimArray(-222000.0, "kpc"), "mass": SimArray(3.0, "Msol")}),
        )
    )
    fresh = recipe.run(particles(), store=store, sim_identity=lambda _: identity)
    assert not fresh.from_store
    assert float(fresh.value["mass"].in_units("Msol")) == 1
    assert float(store.fetch(pinned).value["mass"].in_units("Msol")) == 3
    grid = Bin1D("x", 0, 1, 2).with_active([query])
    assert '"measurement_scope_version"' in grid.to_signature().to_json()
    assert calculator_from_signature(grid.to_signature()).to_signature() == grid.to_signature()
    retained = PickMeasurement(source=shift.revert(False) & ParamSum("x"))
    assert '"measurement_scope_version"' not in Pipeline({"probe": retained}).to_signature().to_json()


def test_temporary_scope_propagates_through_pipeline_and_mixed_chain():
    x, shift = ParamSum("x"), ShiftPosTo("com")
    shifted = x.transform(shift)
    for recipe, previous in (
        (shifted, "0ee7b372b218c577e69436b7bfeedb56307e1c75215c985b1dff734b3ddbe6fa"),
        (Pipeline({"x": shifted}), "27ce41c6ee3da81b87545a666b91ac1658f492bca780d61dd3d2f25443face63"),
        (
            x.transform(shift.revert(False).then(shift)),
            "ffaa33162891632470dfc2b4cc667cdde2d6f0c3300dca9215b27df76ff52078",
        ),
    ):
        signature = recipe.to_signature()
        assert signature.hash != previous
        assert calculator_from_signature(signature.to_json()).to_signature() == signature


def test_branch_revision_separates_managed_copies_from_the_previous_address():
    recipe = Pipeline({"x": ParamSum("x")})
    current = recipe.to_signature()
    payload = current.as_dict()["payload"]
    assert payload["branch_scope_version"] == 2
    payload["branch_scope_version"] = 1
    previous = CalculatorSignature(payload)
    assert previous.hash == "6e22eeef090c3a0fea096eae7e4965501247149911f9983b616d209fb168938c"
    assert current.hash != previous.hash
    with pytest.raises(ValueError, match="branch_scope_version"):
        calculator_from_signature(previous)
    assert calculator_from_signature(current).to_signature() == current


@pytest.mark.parametrize(
    ("build", "previous"),
    [
        (lambda x, t: x, "0a2f522720df7e8e733b16680b6532d52c40d036255d43aee598c4d397c025e1"),
        (lambda x, t: x.filter(Disc(3, 0.1)), "13999e7a7ef17b159f48422bc2139f760884bb13186877de0c8c4c5ff4b4cbb0"),
        (lambda x, t: t, "e929d7322a6028584566b423f6a3e5dd019ecd391da0de7281b04c7303ae204a"),
        (lambda x, t: x.transform(t, revert=False), "8ec3305df064747898713b40b7fcbafd03124481a1d13330968ee1e1393fecf7"),
        (lambda x, t: x.transform(t.revert(False)), "0fa77bd8cfd8533343472496ca09ab5c30b6e9ea1ecf341030ce26340b469154"),
        (
            lambda x, t: x.transform(t.then(t).revert(False)),
            "e079035c7f1f32cfd4114d4ea51fc48e78b9ffa36b3e7d7853d483fa60191cb4",
        ),
        (
            lambda x, t: x.transform(t.revert(False).then(t.revert(False))),
            "f5ca5bda8bd1821f12c7d79ff6cc33e8d554ce707fc12461d2021ce155688321",
        ),
    ],
    ids=["plain", "filter", "direct", "scope", "step", "chain", "all-steps"],
)
def test_unaffected_recipes_keep_their_addresses(build, previous):
    assert build(ParamSum("x"), ShiftPosTo("com")).to_signature().hash == previous
