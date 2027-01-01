"""Current SQL readers respect managed confirmation across independent connections."""

import sqlite3
from dataclasses import replace

import pytest
import test_sql_backends
from sqlalchemy import event, inspect
from test_database import write_snapshot

from pynbodyext import Database
from pynbodyext.calculate import InMemoryResultStore
from pynbodyext.database import DatabasePersistenceError
from pynbodyext.properties import ParamSum
from pynbodyext.sql import SQLAlchemyResultStore
from pynbodyext.sql.publication import save_operations

url = test_sql_backends.url


@pytest.fixture
def reader(url):
    store = SQLAlchemyResultStore(url)
    try:
        # A standalone store can be opened and used before a Database attaches.
        assert store.list_refs() == []
        assert not inspect(store.engine).has_table(save_operations.name)
        yield store
    finally:
        store.engine.dispose()


def interrupt(*args, **kwargs):
    raise OSError("metadata confirmation interrupted")


def test_pending_refresh_blocks_current_without_hiding_pins_or_triggering_a_write(url, reader, tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "snap")
    calc = ParamSum("mass")
    with Database(url) as db:
        first = calc.run(sim).save(db)
        sim["mass"] *= 2
        with monkeypatch.context() as patch, pytest.raises(DatabasePersistenceError) as error:
            patch.setattr(db, "_finish_save", interrupt)
            calc.run(sim, database=db, mode="refresh")
        ref = error.value.result_ref
        current = replace(ref, version_id=None)
        signature = calc.to_signature()
        key = {"sim_signature": ref.sim_signature, "calculator_signature": signature}
        assert reader.pending_operation(ref) == error.value.operation_id
        assert reader.list_refs() == reader.list_refs(sim_signature=ref.sim_signature) == []
        for lookup in (
            lambda: reader.get(**key),
            lambda: reader.has(**key),
            lambda: reader.load(sim_signature=ref.sim_signature, calculator_signature_text=signature.to_json()),
            lambda: current in reader,
            lambda: reader.fetch(current),
            lambda: calc.run(sim, store=reader, sim_identity=lambda _: ref.sim_signature),
        ):
            with pytest.raises(RuntimeError, match=error.value.operation_id):
                lookup()
        assert ref in reader and first in reader
        assert reader.list_versions(current) == [first, ref]
        assert not reader.fetch(first).publication_pending
        pending = reader.fetch(ref)
        assert pending.publication_pending and pending.value == 20
        with pytest.raises(ValueError, match="pending|unconfirmed"):
            InMemoryResultStore().store(pending, **key)
        # Editing the public receipt cannot relabel an unconfirmed payload.
        with pytest.raises(AttributeError):
            pending.publication_pending = False
        pending.store_ref = first
        with pytest.raises(ValueError, match="pending|unconfirmed"):
            InMemoryResultStore().store(pending, **key)
        with pytest.raises(ValueError, match="pending|unconfirmed"):
            reader.store(pending, **key)
        assert reader.list_versions(current) == [first, ref]

        db.recover(ref)
        assert reader.pending_operation(ref) is None
        assert current in reader and reader.list_refs() == [current]
        assert reader.fetch(current).store_ref == reader.get(**key).store_ref == ref
        assert not reader.fetch(ref).publication_pending


def test_pending_reuse_does_not_hide_the_confirmed_producer(url, reader, tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "snap")
    calc = ParamSum("mass")
    with Database(url) as db:
        ref = calc.run(sim).save(db)
        with monkeypatch.context() as patch, pytest.raises(DatabasePersistenceError) as error:
            patch.setattr(db, "_finish_save", interrupt)
            calc.run(sim, database=db)
        assert error.value.result_ref == ref and reader.pending_operation(ref) is None
        assert reader.list_refs() == [replace(ref, version_id=None)]
        hit = reader.get(sim_signature=ref.sim_signature, calculator_signature=calc.to_signature())
        assert hit.store_ref == ref and not hit.publication_pending


def test_receipt_visibility_handles_both_signed_zeros_and_respects_other_prefixes(url, reader, tmp_path, monkeypatch):
    halo = write_snapshot(tmp_path / "snap")[[2, 0, 2]]
    halo._halo_number = -0.0
    with Database(url) as db, monkeypatch.context() as patch:
        patch.setattr(db, "_finish_save", interrupt)
        with pytest.warns(UserWarning, match="replayable selection"), pytest.raises(DatabasePersistenceError) as error:
            ParamSum("mass").run(halo).save(db)
        ref = error.value.result_ref
        signature = ref.sim_signature
        other = replace(ref, sim_signature=(*signature[:-2], 0.0, signature[-1]))
        assert other == ref and other.to_json() != ref.to_json()
        # A distinct store can contain identical immutable bytes, including the version id.
        separate = SQLAlchemyResultStore(reader.engine, table_prefix="other_")
        separate._put(reader._get_version(ref.version_id))
        assert separate.list_refs() == [replace(ref, version_id=None)]
        assert not separate.fetch(other).publication_pending
        if url.get_backend_name() == "sqlite":
            event.listen(reader.engine, "checkout", lambda conn, *_: conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 1))
        assert reader.pending_operation(other) == error.value.operation_id
        assert reader.fetch(other).publication_pending
        for number in (0, False):
            different = replace(ref, sim_signature=(*signature[:-2], number, signature[-1]))
            assert reader.pending_operation(different) is None


def test_listing_uses_one_snapshot_for_pending_receipts_and_current_pointers(url, reader, tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "snap")
    journal = "wal" if url.get_backend_name() == "sqlite" else None
    with Database(url, journal_mode=journal) as writer:
        monkeypatch.setattr(writer, "_finish_save", interrupt)
        interrupted = []

        @event.listens_for(reader.engine, "before_cursor_execute")
        def save_before_pointer_scan(conn, cursor, statement, *args):
            if "record_json" in statement and not interrupted:
                with pytest.raises(DatabasePersistenceError) as error:
                    ParamSum("mass").run(sim).save(writer)
                interrupted.append(error.value.result_ref)

        assert reader.list_refs() == []
        (ref,) = interrupted
        assert reader.list_refs() == [] and reader.list_versions(ref) == [ref]


def test_sqlite_case_insensitive_table_names_share_confirmation(tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "snap")
    with Database(tmp_path / "case.sqlite") as db:
        calc = ParamSum("mass")
        monkeypatch.setattr(db, "_finish_save", interrupt)
        with pytest.raises(DatabasePersistenceError) as failure:
            calc.run(sim).save(db)
        pin = failure.value.result_ref
        reader = SQLAlchemyResultStore(db._engine, create=False, table_prefix="PYNBODYEXT_")
        assert reader.pending_operation(pin) == failure.value.operation_id
        assert reader.fetch(pin).publication_pending
        assert not reader.list_refs()
        with pytest.raises(RuntimeError, match="pending"):
            reader.get(sim_signature=pin.sim_signature, calculator_signature=calc.to_signature())
