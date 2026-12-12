"""A branch includes every recorded node, with exact Study inputs only where known."""

import numpy as np
import pynbody
import pytest
from test_database import CountMass
from test_database_trees import catalogue

import pynbodyext as pe
from pynbodyext.properties import ParamSum


def branch(db, path):
    cats = {}
    for snap in (99, 96, 95, 93):
        cats[snap], _ = catalogue(db, path / f"snap_{snap}", snap)
    cats[95].halos[0].subhalos.register(3)
    data = {
        "SubhaloID": [100, 101, 102, 103, 104],
        "SnapNum": [99, 97, 96, 95, 93],
        "SubfindID": [7, 8, 4, 3, 8],
        "FirstProgenitorID": [101, 102, 103, 104, -1],
        "DescendantID": [-1, 100, 101, 102, 103],
    }
    return db.import_sublink(data, name="galaxy", revision="v1", root=(99, 7), catalogues=cats)


def test_main_branch_only_computes_exact_inputs_and_reuses_earlier_measurements(tmp_path):
    with pe.Database(tmp_path / "db") as db:
        tree = branch(db, tmp_path)
        mass = ParamSum("mass")
        old = mass.run(tree.object((93, 8))).store_ref
        loaded = []

        def loader(path):
            loaded.append(path)
            return pynbody.load(path)

        db.bind_loader("default", loader)
        study = tree.study(calculations={"mass": mass.signature_key})
        assert [p.action for p in study.plan()] == ["compute", "reuse"]
        assert not loaded
        observed = study.collect(missing="keep").timeline
        assert observed.cell((99, 7), "mass").status == "missing"
        assert observed.cell((93, 8), "mass").ref.record_ref == old
        assert not loaded
        table = study.run()
        assert len(loaded) == 1
        time = table.timeline
        assert time.snap_nums == (99, 97, 96, 95, 93)
        assert time.subfind_ids == (7, 8, 4, 3, 8)
        assert time.cell((97, 8), "mass").reason == "unbound_catalogue"
        assert time.cell((96, 4), "mass").reason == "unregistered_subhalo"
        assert time.cell((95, 3), "mass").reason == "unknown_membership"
        assert time.cell((93, 8), "mass").ref.record_ref == old
        values = time.column("mass", units="Msol")
        assert values.mask.tolist() == [False, True, True, True, False]
        assert str(values.units) == "Msol"
        np.testing.assert_allclose(values.compressed(), [3, 3])
        with pytest.raises(KeyError):
            time.cell((98, 7), "mass")
        with pytest.raises(KeyError):
            time.cell((97, 8), "typo")
        assert all(p.action == "reuse" for p in study.plan())
        repeated = study.run().timeline
        assert all(repeated.cell(key, "mass").from_store for key in [(99, 7), (93, 8)])
        assert len(loaded) == 1


def test_branch_keeps_real_zero_and_an_entirely_unbound_sample(tmp_path):
    from test_sublink import columns

    with pe.Database(tmp_path / "db") as db:
        tree = branch(db, tmp_path)
        table = tree.study(root=(95, 3), calculations={"zero": CountMass(scale=0)}).run()
        values = table.timeline.column("zero")
        assert values.mask.tolist() == [True, False]
        assert values[1] == 0
        empty = db.import_sublink(columns(), name="all", revision="v1")
        with pytest.raises(ValueError, match="root"):
            empty.study(calculations={"M": ParamSum("mass")})
        before = len(db.runs)
        table = empty.study(root=(99, 7), calculations={"M": ParamSum("mass")}).run()
        assert table.timeline.snap_nums == (99, 97, 96)
        assert table.timeline.column("M").mask.all()
        assert len(db.runs) == before


def test_timeline_reopens_without_the_database_and_keeps_the_original_coverage(tmp_path):
    import json
    import subprocess
    import sys

    path, export = tmp_path / "box.sqlite", tmp_path / "table.json"
    with pe.Database(path, project="myproject") as db:
        tree = branch(db, tmp_path)
        study = tree.study(calculations={"M": ParamSum("mass")})
        digest = study.save(name="published")
        original = study.run()
        original.save(export)
        assert original.timeline.name == "galaxy"
        assert original.timeline.revision == "v1" and original.timeline.project == "myproject"
        assert study.timeline.snap_nums == original.timeline.snap_nums
        regular = db.study(objects=study.objects, calculations=study.calculations)
        assert regular.timeline is None and regular.definition_id != digest
        plain = regular.collect()
        assert plain.timeline is None
        plain.save(tmp_path / "v1.json")
        legacy = json.loads((tmp_path / "v1.json").read_text())
        assert legacy["definition"]["schema"] == "pynbodyext.database.study/v1"
        assert "timeline" not in legacy["definition"]
        assert pe.StudyTable.load(tmp_path / "v1.json").definition_id == regular.definition_id
        filtered = original.where(lambda row: row.object == original.objects[-1])
        assert filtered.timeline.column("M").mask.tolist() == [True, True, True, True, False]
        assert filtered.timeline.cell((99, 7), "M").reason == "filtered_out"
        assert filtered.timeline.cell((93, 8), "M").ref == original.timeline.cell((93, 8), "M").ref
    with pe.Database(path, read_only=True) as db:
        db.bind_loader("default", lambda _: pytest.fail("loaded particles"))
        restored = db.studies["published"]
        assert restored.definition_id == digest
        assert restored.collect().timeline.cell((99, 7), "M").ref == original.timeline.cell((99, 7), "M").ref
    path.unlink()
    script = """
import sys
from pynbodyext import StudyTable
table = StudyTable.load(sys.argv[1])
assert "sqlalchemy" not in sys.modules
assert table.timeline.snap_nums == (99, 97, 96, 95, 93)
assert table.timeline.cell((95, 3), "M").reason == "unknown_membership"
assert table.timeline.column("M", units="kg").mask.tolist() == [False, True, True, True, False]
"""
    subprocess.run([sys.executable, "-c", script, str(export)], check=True)
    data = json.loads(export.read_text())
    data["definition"]["timeline"]["revision"] = "modified"
    export.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="digest"):
        pe.StudyTable.load(export)


def test_missing_failed_and_unattempted_are_different_on_the_timeline(tmp_path):
    with pe.Database(tmp_path / "db") as db:
        tree = branch(db, tmp_path)
        study = tree.study(calculations={"mass": ParamSum("mass")})
        todo = study.plan()

        def unavailable(_):
            raise OSError("original file unavailable")

        db.bind_loader("default", unavailable)
        result = study.run(cells=[todo[0].selector], errors="collect")
        time = result.timeline
        assert time.cell((99, 7), "mass").status == "failed"
        assert time.cell((99, 7), "mass").ref is None
        assert time.cell((97, 8), "mass").status == "missing"
        assert time.cell((93, 8), "mass").status == "not_run"
        assert time.column("mass").mask.all()
        assert len(result.cells(status="failed")) == 1


def test_timeline_checks_alignment_before_accepting_a_definition(tmp_path):
    from pynbodyext.core.calculate.study.definition import StudyDefinition

    with pe.Database(tmp_path / "db") as db:
        tree = branch(db, tmp_path)
        study = tree.study(calculations={"mass": ParamSum("mass")})
        for index, point in (
            (0, [99, 999, None]),
            (0, [99, 7, "unknown_membership"]),
            (1, [100, 8, "unknown_membership"]),
            (1, [97, 8, "invalid"]),
            (1, [True, 8, "unknown_membership"]),
        ):
            data = study._definition.as_dict()
            data["timeline"]["points"][index] = point
            with pytest.raises(ValueError, match="timeline"):
                StudyDefinition.from_dict(data)
