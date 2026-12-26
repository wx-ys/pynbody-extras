"""Lossless numerical persistence, stable addresses and isolated sample rows."""

import json
from types import SimpleNamespace

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import Pipeline, SampleTable, SignatureCatalog
from pynbodyext.calculate.nodes.expr import ConstantProperty
from pynbodyext.calculate.result.enums import RecordPolicy
from pynbodyext.calculate.runtime.selection_observations import _parameter
from pynbodyext.calculate.store import InMemoryResultStore, ValueCodec
from pynbodyext.calculate.study.table import StudyTable
from pynbodyext.properties import ParamSum


def test_filtered_table_can_add_a_column_without_invalidating_parent_receipts():
    obj = pynbody.new(1)
    obj["mass"][:] = 5
    table = SampleTable({"m": ParamSum("mass")}, store=InMemoryResultStore())
    row = table.add(obj)
    view = table.where(lambda r: True)
    view.add_column("x", ParamSum("x"))
    view.add(obj)
    assert "x" in view.rows[0].refs and set(row.refs) == {"m"}
    restored = SampleTable.from_dict(table.to_dict())
    assert restored.rows[0].refs == row.refs
    assert restored.column("m")[0] == 5


@pytest.mark.parametrize("label", ["name", "identity"])
def test_measurement_cannot_replace_metadata_in_export(label):
    table = SampleTable({label: ParamSum("mass")})
    table.add(pynbody.new(1), name="first")
    with pytest.raises(ValueError, match="metadata"):
        table.to_records(identity=True)
    if label == "identity":
        assert table.to_records()[0]["name"] == "first"


@pytest.mark.parametrize("name", ["sum", "1", "stored:1"])
def test_stored_node_ids_are_unique_in_the_presence_of_output_names(name):
    store = InMemoryResultStore()
    result = Pipeline({name: ParamSum("mass")}).run(
        pynbody.new(1), store=store, default_record_policy=RecordPolicy.FULL
    )
    loaded = store.fetch(result.store_ref)
    child = loaded.named[name]
    assert loaded.get_node(loaded.root.node_id) is loaded.root
    assert loaded.get_node(child.node_id) is child
    assert child.node_id != loaded.root.node_id


@pytest.mark.parametrize(
    "value",
    [
        np.longdouble("1.000000000000000001"),
        np.clongdouble(1 + 2j),
        np.complex64(2 + 3j),
        np.datetime64("2024-04-17"),
        np.timedelta64(4, "ms"),
        np.array([(3, 4.0)], dtype=[("id", "i4"), ("weight", "f4")])[0],
    ],
)
def test_non_native_scalars_keep_dtype_across_portable_codec(value):
    codec = ValueCodec(portable_only=True)
    restored = codec.decode(json.loads(json.dumps(codec.encode(value))))
    assert type(restored) is type(value)
    assert restored.dtype == value.dtype
    np.testing.assert_equal(restored, value)


def test_unrepresentable_selection_parameter_reports_unavailable():
    with pytest.raises(TypeError, match="unsupported"):
        _parameter(np.longdouble("1.000000000000000001"))


def test_array_metadata_cannot_silently_vanish_from_a_record_or_signature():
    quantity = np.array([1.0], dtype=np.dtype("f8", metadata={"unit": "kpc"}))
    with pytest.raises(TypeError, match="metadata"):
        ValueCodec(portable_only=True).encode(quantity)
    assert not ConstantProperty(quantity).to_signature().stable


@pytest.mark.parametrize("key_first", [True, False])
def test_labels_cannot_shadow_the_key_of_another_calculator(key_first):
    catalog = SignatureCatalog()
    mass, x = ParamSum("mass"), ParamSum("x")
    key = mass.to_signature().hash
    if key_first:
        catalog.add(mass)
        with pytest.raises(ValueError, match="label"):
            catalog.add(x, label=key)
        assert catalog.key(key) == key
    else:
        other = catalog.add(x, label=key)
        with pytest.raises(ValueError, match="label"):
            catalog.add(mass)
        assert catalog.key(key) == other


def test_redshift_ranking_preserves_small_asymmetries_until_after_comparison():
    left = SimpleNamespace(timeline=SimpleNamespace(points=[(1, 1, None)], snap_nums=[1]))
    right = SimpleNamespace(timeline=SimpleNamespace(points=[(2, 1, None), (3, 1, None)], snap_nums=[2, 3]))
    (nearest,) = StudyTable.align_redshift(left, right, redshifts={1: 1e-18}, other_redshifts={2: -0.2, 3: 0.2}).matches
    assert nearest.right == (3, 1)
    (offset,) = StudyTable.align_redshift(
        left, right, redshifts={1: -1e-18}, other_redshifts={2: 0.2, 3: 0.3}, max_delta_z=0.2
    ).matches
    assert not offset.matched
