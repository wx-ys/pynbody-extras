"""Check the exact saved receipt once when completing a Run or a standalone save."""

from __future__ import annotations

import pytest
from test_database import write_snapshot

import pynbodyext as pe
from pynbodyext.properties import ParamSum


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
