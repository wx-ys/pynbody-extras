"""Reject ambiguous historical identifiers before decoding or selecting measurements."""

import json
from dataclasses import dataclass

import pytest
from test_result_versions import save

from pynbodyext.calculate import (
    CalculatorBase,
    CalculatorSignature,
    ConstantProperty,
    InMemoryResultStore,
    Pipeline,
    Post,
    RecordRef,
    ResultRecord,
)
from pynbodyext.calculate.store import SignatureMismatchError
from pynbodyext.calculate.store.catalog import SignatureCatalog
from pynbodyext.properties import ParamSum


def test_duplicate_record_and_recipe_fields_cannot_retarget_a_pin():
    store = InMemoryResultStore()
    first = save(store, 10)
    save(store, 20)
    record = store._versions[first.version_id]
    for loader, text, extra in (
        (RecordRef, first.to_json(), '"version_id":null'),
        (ResultRecord, record, '"version_id":"different"'),
        (CalculatorSignature, ParamSum("mass").signature_text(), '"payload":{}'),
        (SignatureCatalog, store.catalog().to_json(), '"entries":[]'),
    ):
        with pytest.raises(ValueError, match="duplicate JSON field"):
            loader.from_json(text[:-1] + "," + extra + "}")
    assert store.fetch(first).value == 10


def test_duplicate_recipe_output_labels_cannot_hide_a_measurement():
    data = json.loads(Pipeline({"m": ParamSum("mass"), "x": ParamSum("x")}).signature_text())
    data["payload"]["outputs"][1]["key"] = "m"
    with pytest.raises(ValueError, match="duplicate"):
        CalculatorBase.from_signature(data)


def test_mapping_versions_and_decoded_keys_are_checked():
    original = ConstantProperty({"q": 2, "f": 3}).signature_text()
    data = json.loads(original)
    assert CalculatorBase.from_signature(data).signature_text() == original
    mapping = data["payload"]["value"]
    for marker in (True, 2):
        mapping["order_version"] = marker
        with pytest.raises(ValueError, match="order_version"):
            CalculatorBase.from_signature(data)
    mapping.pop("order_version")
    mapping["items"].append(mapping["items"][0])
    with pytest.raises(ValueError, match="duplicate"):
        CalculatorBase.from_signature(data)


def test_named_post_parameters_can_contain_ordered_measurements():
    @dataclass(frozen=True)
    class FirstEntry(Post, name="first_ordered_measurement"):
        entries: dict

        def process(self, value):
            return next(iter(self.entries.values()))

    a = FirstEntry({"x": 1, "y": 2})(ParamSum("mass"))
    b = FirstEntry({"y": 2, "x": 1})(ParamSum("mass"))
    assert a.signature_key != b.signature_key
    assert CalculatorBase.from_key(b.signature_key).process(None) == 2


def test_labels_cannot_shadow_different_recipe_prefixes_in_either_order():
    x, m = ParamSum("x"), ParamSum("mass")
    short = x.to_signature().hash[:12]
    catalog = SignatureCatalog()
    catalog.add(x)
    with pytest.raises(ValueError, match="prefix"):
        catalog.add(m, label=short)
    assert catalog[short].hash == x.to_signature().hash
    catalog = SignatureCatalog()
    catalog.add(m, label=short)
    with pytest.raises(ValueError, match="prefix"):
        catalog.add(x)
    assert catalog[short].hash == m.to_signature().hash


@pytest.mark.parametrize("column", ["sim_signature", "calculator_signature_hash"])
def test_sql_index_cannot_contradict_the_payload_even_on_pinned_reads(column):
    pytest.importorskip("sqlalchemy")
    from pynbodyext.sql import SQLAlchemyResultStore

    store = SQLAlchemyResultStore("sqlite://")
    try:
        ref = save(store, 10)
        with store.engine.begin() as conn:
            conn.execute(store.versions_table.update().values({column: "wrong"}))
        with pytest.raises(SignatureMismatchError, match="metadata"):
            store.fetch(ref)
        with pytest.raises(SignatureMismatchError, match="metadata"):
            store.list_versions(ref)
        with pytest.raises(SignatureMismatchError, match="metadata"):
            store.list_refs()
    finally:
        store.engine.dispose()
