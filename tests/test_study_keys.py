"""Readable calculator keys use the same Study and cache as live recipes."""

import pytest
from test_database import write_snapshot

import pynbodyext as pe
from pynbodyext.filters import Sphere
from pynbodyext.properties import ParamSum


def test_study_freezes_readable_key_without_constructing_or_loading(tmp_path, monkeypatch):
    with pe.Database(tmp_path / "db") as db:
        obj = db.register(write_snapshot(tmp_path / "snap"), simulation="box", snapshot="99")
        calc = ParamSum("mass").filter(Sphere("30 kpc"))
        key = calc.signature_key
        live = db.study(objects=[obj], calculations={"M": calc})
        hit = live.run().cell(obj, "M")
        db.bind_loader("default", lambda path: pytest.fail("loaded particles"))
        monkeypatch.setattr(ParamSum, "__init__", lambda *args: pytest.fail("constructed during a cache hit"))
        study = db.study(objects=[obj], calculations={"M": key})
        assert study.definition_id == live.definition_id
        assert study.plan()[0].action == "reuse"
        assert study.collect().cell(obj, "M").ref == hit.ref
        assert study.run().cell(obj, "M").ref == hit.ref
        with pytest.raises(ValueError, match="signature key"):
            db.study(objects=[obj], calculations={"M": "mass"})


def test_study_key_rebuilds_on_a_cache_miss(tmp_path):
    with pe.Database(tmp_path / "db") as db:
        obj = db.register(write_snapshot(tmp_path / "snap"), simulation="box", snapshot="99")
        calc = ParamSum("mass")
        study = db.study(objects=[obj], calculations={"M": calc.signature_key})
        assert study.plan()[0].action == "compute"
        table = study.run()
        assert float(table.column("M", units="Msol")[0]) == pytest.approx(10.0)
        assert calc.run(obj).store_ref == table.cell(obj, "M").ref.record_ref
