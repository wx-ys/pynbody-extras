"""Particle budgets use validated registration metadata and retain stream order."""

import numpy as np
import pytest
from pynbody.halo.number_array import HaloNumberCatalogue
from test_database import CountMass, write_snapshot

import pynbodyext as pe


def test_particle_budget_is_greedy_and_counts_selections_without_loading(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    sim["grp"] = np.array([0, 0, 0, 1])
    with pe.Database(tmp_path / "db") as db:
        root = db.register(sim, simulation="box", snapshot="99")
        cat = db.register_catalogue(root, HaloNumberCatalogue(sim, array="grp"), name="groups")
        small = cat.halos[0].subhalos.register(7, particles=sim[[0, 1]])
        one = cat.halos[0].subhalos.register(8, particles=sim[[2]])
        db.bind_loader("default", lambda *_: pytest.fail("planning loaded particles"))
        rows = [small, root, cat.halos[0], cat.halos[1], one, small]
        # Counts 2,4,3,1,1,2. The 4-particle root exceeds the budget on its own.
        columns = {"M": CountMass()}
        refs = db.study(objects=rows[:-1], calculations=columns).objects
        consumed = []

        def stream():
            for obj in [refs[0], root, refs[2], cat.halos[1], one, small]:
                consumed.append(obj)
                yield obj

        batches = db.study_batches(objects=stream(), calculations=columns, batch_size=2, max_particles=3)
        assert not consumed
        first = next(batches)
        assert len(consumed) == 2  # one lookahead, the oversized root
        assert first.objects == refs[:1]
        columns.clear()
        assert next(batches).objects == refs[1:2] and len(consumed) == 2
        assert next(batches).objects == refs[2:3] and len(consumed) == 3
        tail = list(batches)
        assert [s.objects for s in tail] == [refs[3:5], refs[:1]]
        assert all(tuple(s.calculations) == ("M",) for s in tail)
        assert db.runs == []


def test_particle_budget_splits_catalogue_pages_and_keeps_live_bindings(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    sim["grp"] = np.array([5, 5, 5, 8])
    with pe.Database(tmp_path / "db") as db:
        snap = db.register(sim, simulation="box", snapshot="99")
        cat = db.register_catalogue(snap, HaloNumberCatalogue(sim, array="grp"), name="groups")
        calc = CountMass()
        rows = db.study(objects=cat.halos, calculations={"M": calc}).objects
        batches = list(db.study_batches(objects=cat.halos, calculations={"M": calc}, batch_size=32, max_particles=2))
        assert [s.objects for s in batches] == [rows[:1], rows[1:]]
        assert int(batches[0].run().cell(rows[0], "M").value) == 6
        calc.scale = 3
        with pytest.raises(ValueError, match="signature"):
            batches[1].plan()


def test_prefetched_row_cannot_start_a_study_after_closing_the_database(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with pe.Database(tmp_path / "db") as db:
        rows = [db.register(sim, simulation="box", snapshot=str(s)) for s in (99, 98)]
        batches = db.study_batches(objects=rows, calculations={}, batch_size=10, max_particles=5)
        assert len(next(batches).objects) == 1
    with pytest.raises(RuntimeError, match="closed"):
        next(batches)


@pytest.mark.parametrize("bad", [True, 0, -1, 1.25, "3"])
def test_invalid_particle_budget_fails_before_consuming_objects(tmp_path, bad):
    def forbidden():
        pytest.fail("consumed input")
        yield

    with pe.Database(tmp_path / "db") as db, pytest.raises(ValueError, match="max_particles"):
        next(db.study_batches(objects=forbidden(), calculations={}, batch_size=3, max_particles=bad))
