"""Study metadata checks scale with input rows, calculation columns and distinct roots."""

from collections import Counter

import numpy as np
import pynbody
import pytest
from pynbody.halo.number_array import HaloNumberCatalogue
from sqlalchemy import event
from test_database import CountMass, write_snapshot

import pynbodyext as pe
from pynbodyext.database.catalogues import Halo
from pynbodyext.orm.models import Recipe


@pytest.fixture
def sample(tmp_path):
    sim = write_snapshot(tmp_path / "snapshot")
    sim["grp"] = np.array([1, 1, 1, 1])
    with pe.Database(tmp_path / "results.sqlite") as db:
        rows = []
        for snapshot, count in (("99", 2), ("98", 1)):
            root = db.register(sim, simulation="box", snapshot=snapshot)
            cat = db.register_catalogue(root, HaloNumberCatalogue(sim, array="grp"), name="groups")
            for i in range(count):
                rows.append(cat.halos[1].subhalos.register(i, particles=sim[[i]]))
        study = db.study(objects=rows, calculations={"mass": CountMass(), "twice": CountMass(scale=2)})
        yield db, study, rows


@pytest.mark.parametrize("operation", ["plan", "collect", "run"])
def test_study_resolves_each_subhalo_just_once(sample, monkeypatch, operation):
    db, study, rows = sample
    original = Halo._exact_description
    reads = Counter()
    loads = []

    def load(path):
        loads.append(path)
        return pynbody.load(path)

    def describe(obj):
        reads[obj.object_id] += 1
        return original(obj)

    monkeypatch.setattr(Halo, "_exact_description", describe)
    db.bind_loader("default", load)
    if operation == "collect":
        assert len(study.collect(missing="keep").cells(status="missing")) == 6
    elif operation == "run":
        assert len(study.run(mode="manual").cells(status="succeeded")) == 6
    else:
        assert [cell.action for cell in study.plan()] == ["compute"] * 6
    assert reads == Counter(row.object_id for row in rows)
    assert len(loads) == (6 if operation == "run" else 0)


@pytest.mark.parametrize("operation", ["plan", "run"])
def test_study_preflight_checks_each_column_and_missing_root_once(sample, monkeypatch, operation):
    db, study, _ = sample
    counts = Counter()
    prepare, coordinate = db._repo._prepare_load, db._coordinate
    executing = False

    def count_recipes(conn, cursor, statement, parameters, context, executemany):
        if not executing and Recipe.__tablename__ in statement:
            counts["recipes"] += 1

    def check_root(*args, **kwargs):
        if not executing:
            counts["roots"] += 1
        return prepare(*args, **kwargs)

    def execute(*args, **kwargs):
        nonlocal executing
        executing = True
        return coordinate(*args, **kwargs)

    event.listen(db._engine, "before_cursor_execute", count_recipes)
    monkeypatch.setattr(db._repo, "_prepare_load", check_root)
    monkeypatch.setattr(db, "_coordinate", execute)
    if operation == "plan":
        assert [cell.action for cell in study.plan()] == ["compute"] * 6
    else:
        assert len(study.run().cells(status="succeeded")) == 6
    assert counts == {"recipes": 2, "roots": 2}


def test_selected_cells_still_validate_unselected_rows(sample, monkeypatch):
    db, study, rows = sample
    first = study.plan()[0].selector
    original = Halo._exact_description

    def describe(obj):
        if obj.object_id == rows[-1].object_id:
            raise ValueError("invalid unselected row")
        return original(obj)

    monkeypatch.setattr(Halo, "_exact_description", describe)
    with pytest.raises(ValueError, match="invalid unselected row"):
        study.run(cells=[first])
    assert not db.runs
