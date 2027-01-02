"""Guard manual writes before encoding or publishing a reusable result."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from store_helpers import version_store as version_store

from pynbodyext.calculate import ConstantProperty, InMemoryResultStore, Pipeline, RecordRef, ResultRecord
from pynbodyext.calculate.result.enums import NodeStatus
from pynbodyext.filters import Sphere
from pynbodyext.properties import ParamSum

IDENTITY = ("sim", "two-gas", (1, True))


@pytest.fixture
def particles():
    sim = pynbody.new(gas=2)
    sim["mass"] = SimArray([1.0, 3.0], "Msol")
    sim["pos"] = SimArray([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], "kpc")
    return sim


@pytest.mark.parametrize("mode", ["collect", "collect_partial"])
def test_failed_run_cannot_be_published_manually(store, particles, mode):
    calc = Pipeline({"good": ParamSum("mass"), "missing": ParamSum("absent_field")})
    result = calc.run(particles, store=store, sim_identity=lambda _: IDENTITY, errors=mode)
    assert result.errors and result.store_ref is None
    assert (result.root.status == NodeStatus.OK) == (mode == "collect_partial")
    address = {"sim_signature": IDENTITY, "calculator_signature": calc.to_signature()}
    assert not store.list_refs()
    with pytest.raises(ValueError, match="failed"):
        store.store(result, **address)
    assert not store.list_refs()
    assert not store.list_versions(RecordRef(IDENTITY, calc.to_signature().hash))
    retry = calc.run(particles, store=store, sim_identity=lambda _: IDENTITY, errors=mode)
    assert not retry.from_store and retry.errors


def test_mass_cannot_replace_position_sum_or_its_history(store, particles, monkeypatch):
    x = ParamSum("x")
    pin = x.run(particles, store=store, sim_identity=lambda _: IDENTITY).store_ref
    actual = ParamSum("mass").run(particles, sim_identity=lambda _: IDENTITY)
    assert float(actual.value.in_units("Msol")) == 4
    before = store.list_refs()
    with monkeypatch.context() as patch:
        patch.setattr(store.codec, "encode_result", lambda _: pytest.fail("encoded a conflicting write"))
        with pytest.raises(ValueError, match="calculator"):
            store.store(actual, sim_signature=IDENTITY, calculator_signature=x.to_signature())
    assert actual.store_ref is None
    assert store.list_refs() == before and store.list_versions(pin) == [pin]
    hit = x.run(particles, store=store, sim_identity=lambda _: IDENTITY, cache=False)
    assert hit.from_store and hit.store_ref == pin
    assert float(hit.value.in_units("kpc")) == float(store.fetch(pin).value.in_units("kpc")) == 30


@pytest.mark.parametrize("other", [("sim", "two-gas", (True, True)), ("sim", "two-gas", (1.0, True))])
def test_existing_input_identity_cannot_be_relabelled(store, particles, other):
    calc = ParamSum("mass")
    result = calc.run(particles, sim_identity=lambda _: IDENTITY)
    assert IDENTITY == other  # Python tuple equality would let this through.
    with pytest.raises(ValueError, match="input"):
        store.store(result, sim_signature=other, calculator_signature=calc.to_signature())
    assert store.list_refs() == []


def test_session_alias_retains_origin_and_pins_the_resave_address(store, particles):
    calc = ConstantProperty(None)
    live = calc.run(particles)
    address = {"sim_signature": IDENTITY, "calculator_signature": calc.to_signature()}
    first = store.store(live, **address)
    read = store.fetch(first)
    assert read.ok and read.value is None
    assert read.provenance.sim_signature == live.provenance.sim_signature
    second = store.store(read, **address)
    with pytest.raises(ValueError, match="receipt"):
        store.store(read, sim_signature=("sim", "other"), calculator_signature=calc.to_signature())
    assert store.list_versions(first) == [first, second]
    assert store.fetch(first).value is None and store.fetch(second).value is None


@pytest.mark.parametrize("fault", ["address", "unpinned", "provenance"])
def test_fetched_input_and_address_survive_receipt_substitution(store, particles, fault, monkeypatch):
    calc = ParamSum("mass")
    signature = calc.to_signature()
    first = {"sim_signature": IDENTITY, "calculator_signature": signature}
    second = {**first, "sim_signature": ("sim", "two-gas", (1, 1))}
    # Python tuple equality alone would alias the bool and integer coordinates.
    assert first["sim_signature"] == second["sim_signature"]
    particles["mass"][:] = [6, 3]
    a = store.store(calc.run(particles), **first)
    particles["mass"][:] = [1, 3]
    b = store.store(calc.run(particles), **second)
    loaded = store.fetch(a)
    if fault == "provenance":
        altered = replace(loaded, provenance=replace(loaded.provenance, sim_signature=IDENTITY))
        destination = first
    elif fault == "unpinned":
        altered = replace(loaded, store_ref=replace(a, version_id=None))
        destination = first
    else:
        altered = replace(loaded, store_ref=b)
        destination = second

    with monkeypatch.context() as patch:
        patch.setattr(store.codec, "encode_result", lambda _: pytest.fail("encoded a conflicting re-save"))
        with pytest.raises(ValueError, match="receipt|input"):
            store.store(altered, **destination)

    for address, pin, expected in ((first, a, 9), (second, b, 4)):
        assert store.list_versions(pin) == [pin]
        assert store.get(**address).store_ref == pin
        assert float(store.fetch(pin).value.in_units("Msol")) == expected

    copy = store.store(loaded, **first)
    latest = replace(loaded, store_ref=copy)
    again = store.store(latest, **first)
    assert store.list_versions(a) == [a, copy, again]
    assert float(store.fetch(again).value.in_units("Msol")) == 9


def test_full_record_keeps_a_retained_null_named_output(store, particles):
    calc = Pipeline({"mass": ParamSum("mass"), "empty": ConstantProperty(None)})
    result = calc.run(particles, store=store, sim_identity=lambda _: IDENTITY, default_record_policy="full")
    assert result.named["empty"].record.stored_value
    saved = store.fetch(result.store_ref)
    assert saved.ok and saved.value["empty"] is None
    assert saved.named["empty"].record.stored_value and saved.named["empty"].record.value is None
    assert float(saved.named["mass"].record.value.in_units("Msol")) == 4


def test_record_keeps_executed_recipe_for_equivalent_requested_numbers(particles):
    executed = ParamSum("mass").filter(Sphere(25))
    equivalent = ParamSum("mass").filter(Sphere(25.0))
    store = InMemoryResultStore()
    result = executed.run(particles)
    result.calculator = None
    captured, verified = ResultRecord.validate_write(
        result, sim_signature=IDENTITY, calculator_signature=equivalent.to_signature()
    )
    assert captured is not result and captured.value == result.value
    assert verified.to_json() == executed.to_signature().to_json()
    assert result.store_ref is None
    pin = store.store(result, sim_signature=IDENTITY, calculator_signature=equivalent.to_signature())
    assert store.fetch(pin).provenance.calculator_signature_text == executed.to_signature().to_json()


def test_arithmetic_type_change_cannot_relabel_a_completed_result(particles):
    executed = ConstantProperty(2).run(particles)
    with pytest.raises(ValueError, match="conflicts with execution provenance"):
        ResultRecord.validate_write(
            executed, sim_signature=IDENTITY, calculator_signature=ConstantProperty(2.0).to_signature()
        )


def test_replaced_provenance_cannot_override_the_executed_node(particles):
    store = InMemoryResultStore()
    mass, x = ParamSum("mass"), ParamSum("x")
    position = x.run(particles)
    mixed = replace(mass.run(particles), provenance=position.provenance)
    with pytest.raises(ValueError, match="root"):
        store.store(mixed, sim_signature=position.provenance.sim_signature, calculator_signature=x.to_signature())
    assert not store.list_refs()


def test_replaced_provenance_cannot_reassign_an_already_captured_input(particles):
    store = InMemoryResultStore()
    mass = ParamSum("mass")
    original = mass.run(particles, sim_identity=lambda _: ("sim", "old"))
    assert original._save_input.signature == ("sim", "old")
    destination = mass.run(particles, sim_identity=lambda _: ("sim", "new"))
    mixed = replace(original, provenance=destination.provenance)
    with pytest.raises(ValueError, match="input"):
        store.store(mixed, sim_signature=("sim", "new"), calculator_signature=mass.to_signature())
    assert not store.list_refs()


def test_direct_engine_keeps_input_even_without_a_reload_description(particles):
    from pynbodyext.calculate.runtime.engine import EvalEngine

    calc = ParamSum("mass")
    live = EvalEngine(sim_identity=lambda _: IDENTITY).run(calc, particles)
    assert live._save_input is None
    store = InMemoryResultStore()
    pin = store.store(live, sim_signature=IDENTITY, calculator_signature=calc.to_signature())
    other = ("sim", "other")
    changed = replace(live, provenance=replace(live.provenance, sim_signature=other))
    with pytest.raises(ValueError, match="input"):
        store.store(changed, sim_signature=other, calculator_signature=calc.to_signature())
    assert store.list_versions(pin) == [pin] and len(store.list_refs()) == 1


@pytest.mark.parametrize("slot", ["root", "provenance"])
def test_runtime_key_cannot_substitute_an_integer_for_a_boolean(particles, slot):
    calc = ConstantProperty(True)
    live = calc.run(particles)

    def substitute(value):
        if isinstance(value, tuple):
            return tuple(substitute(item) for item in value)
        return 1 if value is True else value

    key = substitute(live.root.signature)
    assert key == live.root.signature and repr(key) != repr(live.root.signature)
    if slot == "root":
        live.root.signature = key
    else:
        live.provenance.calculator_signature = key
    with pytest.raises(ValueError, match="calculator"):
        InMemoryResultStore().store(live, sim_signature=IDENTITY, calculator_signature=calc.to_signature())


def test_encoding_uses_the_checked_metadata_and_output_bindings(particles, monkeypatch):
    from pynbodyext.calculate.store import base

    calc = Pipeline({"a": ConstantProperty(2), "b": ConstantProperty(None)})
    result = calc.run(particles, sim_identity=lambda _: IDENTITY, default_record_policy="full")
    original = base.compute_calculator_key

    def change_caller_after_validation(signature):
        result.provenance.sim_signature = ("sim", "changed")
        result.value["b"] = 77
        result.named["a"].record.value = 101
        result.root.status = NodeStatus.ERROR
        return original(signature)

    monkeypatch.setattr(base, "compute_calculator_key", change_caller_after_validation)
    store = InMemoryResultStore()
    pin = store.store(result, sim_signature=IDENTITY, calculator_signature=calc.to_signature())
    saved = store.fetch(pin)
    assert saved.provenance.sim_signature == IDENTITY
    assert saved.value == {"a": 2, "b": None} and saved.named["a"].record.value == 2


def test_write_capture_borrows_scientific_arrays(particles):
    calc = ConstantProperty(np.arange(32))
    live = calc.run(particles)
    captured, _ = ResultRecord.validate_write(live, sim_signature=IDENTITY, calculator_signature=calc.to_signature())
    assert captured.value is live.value


@pytest.mark.parametrize("fault", ["root", "absent", "hash", "text", "runtime", "session"])
def test_record_validation_precedes_external_codec_side_effects(particles, fault):
    calc = ParamSum("x")
    other = ParamSum("mass").to_signature()
    result = calc.run(particles)
    address = result.provenance.sim_signature
    if fault == "root":
        result.root.status = NodeStatus.ERROR
        assert not result.errors
    elif fault == "absent":
        result.provenance = None
    elif fault == "session":
        address = ("session", "unrelated")
    else:
        fields = {
            "hash": {"calculator_signature_hash": other.hash},
            "text": {"calculator_signature_text": other.to_json()},
            "runtime": {"calculator_signature": other.cache_key()},
        }
        result.provenance = replace(result.provenance, **fields[fault])
    codec = Mock()
    with pytest.raises(ValueError):
        ResultRecord.from_result(result, sim_signature=address, calculator_signature=calc.to_signature(), codec=codec)
    codec.encode_result.assert_not_called()


def test_nan_recipe_survives_a_second_save(store, particles):
    calc = ConstantProperty(float("nan"))
    address = {"sim_signature": IDENTITY, "calculator_signature": calc.to_signature()}
    pin = store.store(calc.run(particles), **address)
    second = store.store(store.fetch(pin), **address)
    assert np.isnan(store.fetch(second).value)


def test_conflicting_historical_provenance_is_readable_but_cannot_be_republished(store, particles):
    mass, x = ParamSum("mass"), ParamSum("x")
    record = ResultRecord.from_result(
        mass.run(particles), sim_signature=IDENTITY, calculator_signature=mass.to_signature(), codec=store.codec
    )
    # Simulate an earlier write with x as the address but mass as the recorded execution.
    record.calculator_signature_text = x.to_signature().to_json()
    record.calculator_signature_hash = x.to_signature().hash
    original = store._put(record)
    historical = store.fetch(original)
    assert float(historical.value.in_units("Msol")) == 4
    with pytest.raises(ValueError, match="runtime key"):
        store.store(historical, sim_signature=IDENTITY, calculator_signature=x.to_signature())
    assert store.list_versions(original) == [original]


def test_unstable_execution_cannot_be_promoted_by_changing_signature_flags(particles):
    from pynbodyext.calculate import LambdaProperty
    from pynbodyext.calculate.store import UnstableSignatureError

    calc = LambdaProperty(lambda sim: 1.0)
    result = calc.run(particles)
    supplied = replace(calc.to_signature(), stable=True)
    store = InMemoryResultStore()
    with pytest.raises(UnstableSignatureError):
        store.store(result, sim_signature=IDENTITY, calculator_signature=supplied)
    assert not store.list_refs()
