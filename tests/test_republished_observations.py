"""Keep evidence for the exact measurement that produced a same-database copy."""

import numpy as np
import pytest
from test_database import write_snapshot

import pynbodyext as pe
from pynbodyext.calculate import Pipeline
from pynbodyext.database import DatabasePersistenceError
from pynbodyext.filters import HighPass
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


def measurement(*, pipeline=False):
    calc = ParamSum("mass")
    if pipeline:
        calc = Pipeline({"mass": calc, "position": ParamSum("x")})
    return calc.transform(ShiftPosTo(np.array([1.0, 0.0, 0.0]))).filter(HighPass("mass", 2.5))


def assert_parent(db, copy, parent, *, copied, source=None):
    assert copy != parent
    assert db.describe(copy)["copied_from"] == {
        "database_id": (source if source is not None else db).database_id,
        "ref": parent.to_json(),
        "observations_copied": copied,
    }


def evidence(db, ref):
    outputs = {}
    for hit in db.results.where(ref=ref):
        assert hit.context_recorded and hit.members.recorded
        assert hit.context.complete and hit.context.steps
        use = hit.members.one()
        assert use.ref.record_ref == ref
        outputs[hit.output_path] = (hit.object_locator, hit.context, use.origin.id, use.occurrence_path, use.role)
    assert outputs
    return outputs


def test_encoded_comparison_is_typed_and_ignores_only_publication_facts(tmp_path):
    from dataclasses import replace

    from pynbodyext.database.member_storage import same_measurement

    sim = write_snapshot(tmp_path / "particles")
    with pe.Database(tmp_path / "db") as db:
        ref = measurement().run(sim, database=db).store_ref
        source = db._store._require_ref(ref).record

    assert same_measurement(source, replace(source, version_id="copy", created_at=0, pretty_key="label"))
    assert not same_measurement(source, replace(source, value={**source.value, "units": "kg"}))
    assert not same_measurement(source, replace(source, provenance={**source.provenance, "started_at": 0.0}))
    typed = replace(source, value={"__kind": "bool", "value": True})
    assert not same_measurement(typed, replace(typed, value={"__kind": "bool", "value": 1}))
    assert not same_measurement(source, replace(source, value={"unknown": object()}))


def test_cache_hit_copy_keeps_each_confirmed_output_without_remeasurement(tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "particles")
    calc = measurement(pipeline=True)
    path = tmp_path / "db"
    with pe.Database(path) as db:
        original = calc.run(sim, database=db).store_ref
        before = evidence(db, original)
        assert set(before) == {("mass",), ("position",)}
        hit = calc.run(sim, database=db)
        assert hit.from_store and hit.store_ref == original and hit.selection_observations is None

        def unexpected(*args, **kwargs):
            pytest.fail("copying a cache hit must not read particles or execute the filter")

        db.bind_loader("default", unexpected)
        monkeypatch.setattr(HighPass, "calculate", unexpected)
        copy = hit.save(db, name="confirmed-copy")
        assert_parent(db, copy, original, copied=True)
    with pe.Database(path, read_only=True) as reader:
        assert evidence(reader, copy) == evidence(reader, original) == before
        for hit in reader.results.where(ref=copy):
            np.testing.assert_array_equal(hit.members.one().load(frame="selection")["x"], [5.0, 8.0])


def test_copy_of_old_pin_after_refresh_and_recovery_uses_that_version(tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "particles")
    calc = measurement()
    path = tmp_path / "db"
    with pe.Database(path) as db:
        first = calc.run(sim, database=db)
        sim["mass"][:] = [3, 4, 1, 2]
        current = calc.run(sim, database=db, mode="refresh")
        assert first.value == current.value == 7
        parent = first.store_ref
        expected = evidence(db, parent)
        assert evidence(db, current.store_ref) != expected

        def fail(operation_id):
            raise OSError("interrupted before confirmation")

        with monkeypatch.context() as patch:
            patch.setattr(db, "_finish_save", fail)
            with pytest.raises(DatabasePersistenceError) as failure:
                db.fetch(parent).save(db)
        copy = failure.value.result_ref
        assert not list(db.results.where(ref=copy))
    with pe.Database(path) as db:
        for _ in range(2):
            db.recover(copy, operation_id=failure.value.operation_id)
        assert_parent(db, copy, parent, copied=True)
        assert evidence(db, copy) == evidence(db, parent) == expected
        assert evidence(db, current.store_ref) != expected
        np.testing.assert_array_equal(
            db.results.where(ref=copy).one().members.one().load(frame="selection")["x"], [5, 8]
        )


@pytest.mark.parametrize("change", ["root", "named", "other_database"])
def test_changed_or_foreign_copy_records_parent_without_claiming_measurement(tmp_path, change):
    sim = write_snapshot(tmp_path / "particles")
    with pe.Database(tmp_path / "db") as db, pe.Database(tmp_path / "other") as other:
        parent = measurement(pipeline=True).run(sim, database=db).store_ref
        stored = db.fetch(parent)
        target = db
        if change == "root":
            stored.value["mass"] = stored.value["mass"] * 2
        elif change == "named":
            stored.named["mass"].record.value = stored.named["mass"].record.value * 2
        else:
            target = other

        copy = stored.save(target)
        assert_parent(target, copy, parent, copied=False, source=db)
        hits = list(target.results.where(ref=copy))
        assert len(hits) == 2
        for hit in hits:
            assert not hit.context_recorded and not hit.members.recorded and not len(hit.members)
        assert len(evidence(db, parent)) == 2

        # A later same-database copy cannot reconstruct evidence absent at its own source.
        again = target.fetch(copy).save(target)
        assert_parent(target, again, copy, copied=False)
        assert all(not hit.context_recorded for hit in target.results.where(ref=again))
