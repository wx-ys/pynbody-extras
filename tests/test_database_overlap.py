"""Metadata-only comparisons on the same Database and snapshot revision."""

import json

import numpy as np
import pytest
from pynbody.halo.number_array import HaloNumberCatalogue

import pynbodyext as pe
from test_database import write_snapshot


def test_catalogue_host_is_distinct_from_particle_containment(tmp_path):
    sim = write_snapshot(tmp_path / "snapshot_099")
    sim["grp"] = np.array([5, 5, 8, -1])
    path = tmp_path / "analysis.sqlite"
    with pe.Database(path) as db:
        root = db.register(sim, simulation="box", snapshot="099")
        catalogue = db.register_catalogue(root, HaloNumberCatalogue(sim, array="grp", ignore=-1), name="groups")
        host = catalogue.halos[5]
        host.subhalos.register(10, particles=sim[[0, 0, 2]])
        host.subhalos.register(11)
        root.members.register("dm")
        n_selections = len(root.selections)

    with pe.Database(path, read_only=True) as db:
        db.bind_loader("default", lambda path: pytest.fail("overlap must never load particles"))
        root = db.snapshots["099"]
        host = root.halos[5]
        sub = host.subhalos[10]
        assert sub.host_locator == host.object_locator
        relation = sub.overlap(host)
        assert relation.left_fraction == relation.right_fraction == 0.5
        assert not relation.is_subset
        assert host.overlap(root).is_subset
        assert host.overlap(root.halos[8]).intersection_count == 0
        assert root.overlap(root.members["dm"]).same_sequence
        with pytest.raises(NotImplementedError, match="selection"):
            host.subhalos[11].overlap(host)
        assert len(root.selections) == n_selections


def test_overlap_rejects_incompatible_sources(tmp_path):
    sim = write_snapshot(tmp_path / "snapshot_099")
    with pe.Database(tmp_path / "a") as a, pe.Database(tmp_path / "b") as b:
        root = a.register(sim, simulation="box", snapshot="099", revision="v1")
        other = b.register(sim, simulation="box", snapshot="099", revision="v1")
        with pytest.raises(ValueError, match="database"):
            root.overlap(other)
        with pytest.raises(TypeError, match="Input"):
            root.overlap(sim)
        other_revision = a.register(sim, simulation="box", snapshot="099", revision="v2")
        with pytest.raises(ValueError, match="root"):
            root.overlap(other_revision)


def test_overlap_validates_saved_selection_before_using_its_indices(tmp_path):
    from pynbodyext.database.models import InputInfo

    sim = write_snapshot(tmp_path / "snapshot_099")
    with pe.Database(tmp_path / "analysis.sqlite") as db:
        root = db.register(sim, simulation="box", snapshot="099")
        member = root.members.register("dm")
        with db._repo.session() as session, session.begin():
            row = session.get(InputInfo, member.input_id)
            description = json.loads(row.description)
            description["root_count"] += 1
            row.description = json.dumps(description)
        with pytest.raises(ValueError, match="root"):
            root.overlap(member)
