"""Check the exact saved receipt once when completing a Run or a standalone save."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from unittest.mock import Mock

import pytest
from sqlalchemy import event
from test_database import write_snapshot

import pynbodyext as pe
from pynbodyext.calculate import CalculatorSignature
from pynbodyext.calculate.study.table import SavedResultRef
from pynbodyext.database import DatabasePersistenceError
from pynbodyext.properties import ParamSum


@pytest.mark.parametrize("scoped", [False, True])
def test_database_fetch_reuses_verified_signature_without_changing_rebuild_policy(tmp_path, monkeypatch, scoped):
    sim = write_snapshot(tmp_path / "snap")
    with pe.Database(tmp_path / "db") as db:
        calc = ParamSum("mass")
        ref = calc.run(sim).save(db)
        receipt = SavedResultRef(db.database_id, ref) if scoped else ref
        parse = Mock(wraps=CalculatorSignature.from_json)
        monkeypatch.setattr(CalculatorSignature, "from_json", parse)
        result = db.fetch(receipt)
        assert (result.calculator is None) == scoped
        assert result.store_ref == ref
        parse.assert_called_once_with(calc.to_signature().to_json())


@pytest.mark.parametrize("operation", ["where", "pinned", "get", "listing", "recover"])
def test_pending_halo_receipt_uses_typed_identity_across_signed_zero(tmp_path, monkeypatch, operation):
    sim = write_snapshot(tmp_path / "snap")
    halo = sim[[2, 0, 2]]
    calc = ParamSum("mass")

    def fail(*args):
        raise OSError("confirmation unavailable")

    with pe.Database(tmp_path / "db") as db:
        halo._halo_number = -0.0
        with pytest.warns(UserWarning, match="replayable selection"):
            first = calc.run(halo).save(db)
        halo._halo_number = 0.0
        with monkeypatch.context() as patch:
            patch.setattr(db, "_finish_save", fail)
            with pytest.warns(UserWarning, match="replayable selection"), pytest.raises(DatabasePersistenceError) as err:
                calc.run(halo).save(db)
        receipt = err.value.result_ref
        other = replace(receipt, sim_signature=first.sim_signature)
        assert other == receipt and other.to_json() != receipt.to_json()
        assert db.results.where(ref=first).one().ref.record_ref == first
        if operation == "where":
            assert not db.results.where()
        elif operation == "pinned":
            assert not db.results.where(ref=receipt)
        elif operation == "listing":
            results = next(iter(db.snapshots["snap"].selections)).results
            assert len(results) == 0
            assert receipt.version_id not in repr(results)
            db.recover(other)
            assert len(results) == 1
            assert receipt.version_id in repr(results)
        elif operation == "get":
            selected = next(iter(db.snapshots["snap"].selections))
            # One pointer expands to two JSON spellings, forcing separate SQL batches.
            event.listen(db._engine, "checkout", lambda conn, *_: conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 1))
            with pytest.raises(DatabasePersistenceError) as blocked:
                selected.results[calc]
            assert blocked.value.operation_id == err.value.operation_id
        else:
            event.listen(db._engine, "checkout", lambda conn, *_: conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 16))
            for number in (0, False):
                wrong = (*receipt.sim_signature[:-2], number, receipt.sim_signature[-1])
                with pytest.raises(KeyError):
                    db.recover(replace(receipt, sim_signature=wrong))
            db.recover(other)
            assert db.results.where().one().ref.record_ref == receipt


def test_study_rechecks_current_after_preflight_and_validates_run_receipt_once(tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "snap")
    with pe.Database(tmp_path / "db") as db:
        obj = db.register(sim, simulation="box", snapshot="99")
        calc = ParamSum("mass")
        study = db.study(objects=[obj], calculations={"mass": calc})
        old = calc.run(obj).store_ref
        read_version = db._store._get_version
        reads = []
        refreshed = []

        def refresh_during_preflight(version):
            reads.append(version)
            if not refreshed:
                with pe.Database(db.path) as other:
                    refreshed.append(calc.run(other.snapshots[obj.key], mode="refresh").store_ref)
            return read_version(version)

        monkeypatch.setattr(db._store, "_get_version", refresh_during_preflight)
        cell = study.run().cell(obj, "mass")
        current = refreshed[0]
        assert cell.from_store and cell.ref.record_ref == current != old
        assert reads == [old.version_id, current.version_id, current.version_id]


@pytest.mark.parametrize("with_run", [True, False])
def test_recovery_requires_the_exact_saved_version_even_after_refresh(tmp_path, monkeypatch, with_run):
    sim = write_snapshot(tmp_path / "snap")
    with pe.Database(tmp_path / "db") as db:
        calc = ParamSum("mass")
        receipt = calc.run(sim, database=db).store_ref if with_run else calc.run(sim).save(db)
        newer = calc.run(sim, database=db, mode="refresh").store_ref
        assert receipt != newer
        read_version = db._store._get_version
        monkeypatch.setattr(db._store, "_get_version", lambda v: None if v == receipt.version_id else read_version(v))
        with pytest.raises(KeyError, match="saved"):
            db.recover(receipt)
