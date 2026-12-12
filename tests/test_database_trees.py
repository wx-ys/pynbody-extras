"""Versioned SubLink topology joined to catalogue revisions without loading particles."""

import h5py
import numpy as np
import pytest
from pynbody.halo.number_array import HaloNumberCatalogue
from test_database import write_snapshot
from test_sublink import columns

import pynbodyext as pe
from pynbodyext.properties import ParamSum


def catalogue(db, path, snap, simulation="box", label="groups"):
    sim = write_snapshot(path)
    sim["grp"] = np.array([0, 0, 1, 1])
    source = db.register(sim, simulation=simulation, snapshot=str(snap))
    cat = db.register_catalogue(source, HaloNumberCatalogue(sim, array="grp"), name=label, revision="A")
    obj = cat.halos[0].subhalos.register(7 if snap == 99 else 8, particles=sim[[0, 1]])
    return cat, obj


def test_stored_tree_reopens_offline_and_joins_the_original_subhalo(tmp_path):
    path = tmp_path / "tree.hdf5"
    with h5py.File(path, "w") as handle:
        handle.update(columns())
    db_path = tmp_path / "db.sqlite"
    with pe.Database(db_path) as db:
        c99, final = catalogue(db, tmp_path / "snapshot_099", 99)
        c97, early = catalogue(db, tmp_path / "snapshot_097", 97)
        tree = db.import_sublink(path, name="galaxy", revision="v1", root=(99, 7), catalogues={99: c99, 97: c97})
        assert tree.root_key == (99, 7)
        assert tree.object((99, 7)).object_locator == final.object_locator
        assert tree.locate(early).key == (97, 8)
        assert tree.object((97, 8)).host.number == 0
        previous = ParamSum("mass").run(early).store_ref
        with pytest.raises(ValueError, match="already"):
            db.import_sublink(path, name="galaxy", revision="v1")
        assert len(db.import_sublink(path, name="galaxy", revision="v2", root=(97, 8))) == 2
    path.unlink()
    with pe.Database(db_path, read_only=True) as db:
        db.bind_loader("default", lambda _: pytest.fail("loaded particles"))
        tree = db.tree("galaxy", revision="v1")
        assert tree.revision == "v1" and tree.name == "galaxy" and tree.source == str(path)
        assert [node.key for node in tree.main_branch((99, 7))] == [(99, 7), (97, 8), (96, 7)]
        hit = tree.object((97, 8)).results.where(calculator=ParamSum("mass").signature_key).one()
        assert hit.ref.record_ref == previous
        with pytest.raises(KeyError, match="catalogue"):
            tree.object((96, 7))
        assert tree.root_key == (99, 7)
        cropped = db.tree("galaxy", revision="v2")
        assert len(cropped) == 2 and cropped.root_key == (97, 8)
        with pytest.raises(PermissionError):
            db.import_sublink(columns(), name="a", revision="v3")


def test_invalid_binding_or_tree_never_publishes_a_partial_version(tmp_path):
    with pe.Database(tmp_path / "db") as db, pe.Database(tmp_path / "other") as other:
        c99, final = catalogue(db, tmp_path / "a", 99)
        c97, _ = catalogue(db, tmp_path / "b", 97, simulation="other")
        foreign, _ = catalogue(other, tmp_path / "c", 97)
        for mapping in ({99: c99, 97: c97}, {99: c99, 97: foreign}, {97: c99}, {14: c99}):
            with pytest.raises(ValueError):
                db.import_sublink(columns(), name="x", revision="1", catalogues=mapping)
            with pytest.raises(KeyError):
                db.tree("x", revision="1")
        tree = db.import_sublink(columns(), name="x", revision="1", catalogues={99: c99})
        with pytest.raises(ValueError):
            tree.locate(final.host)
        with pytest.raises(ValueError):
            tree.locate(foreign.subhalos[8])
        with pytest.raises(KeyError):
            tree.object((99, 8))


def test_separate_projects_reopen_only_their_own_tree(tmp_path):
    path = tmp_path / "one.sqlite"
    with pe.Database(path, project="A") as db:
        db.import_sublink(columns(), name="box", revision="1", root=(97, 8))
    with pe.Database(path, project="B") as db:
        with pytest.raises(KeyError):
            db.tree("box", revision="1")
        forest = db.import_sublink(columns(), name="box", revision="1")
        assert len(forest) == 4 and forest.root_key is None
    with pe.Database(path, project="A", read_only=True) as db:
        assert len(db.tree("box", revision="1")) == 2
