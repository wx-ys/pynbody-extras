"""Fixed tracers and growing populations on a detached particle timeline."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.halo.number_array import HaloNumberCatalogue

from pynbodyext import Database, StudyTable
from pynbodyext.properties import (
    ParticleSample,
    PhaseSpaceDensity,
    PhaseSpaceDistribution,
    PhaseSpaceMixing,
    particle_trajectories,
)


def stars(ids, factor=1.0):
    sim = pynbody.new(star=len(ids))
    rows = np.asarray(ids, dtype=np.uint64) - np.uint64(2**63)
    x = np.random.default_rng(2).normal(size=(128, 6))[rows]
    sim["iord"] = np.asarray(ids, dtype=np.uint64)
    sim["pos"] = SimArray(x[:, :3], "kpc")
    sim["vel"] = SimArray(x[:, 3:], "km s^-1")
    sim["mass"] = SimArray(factor * (rows.astype(float) + 1), "Msol")
    sim["aform"] = np.where(rows == 0, -1.0, np.where(rows < 70, 0.4, 0.8))
    return sim


def timeline():
    ids = [2**63 + i for i in range(99)]
    calc = ParticleSample(ids, fields={"mass": "Msol", "aform": "1"})
    return ids, {3: calc(stars(ids[5:][::-1], 0.5)), 1: calc(stars(ids[:70])), 2: None}


def test_selection_common_ids_reference_weights_and_birth_windows():
    ids, frames = timeline()
    mix = PhaseSpaceMixing(frames)
    grid = np.array([0, 0.01, 1.0, 10.0, 100.0])
    old = mix.measure(grid, formed=(0, 0.4), k=12, mass_reference=1)
    assert old.snapshots == (1, 2, 3) and old.reasons == (None, "missing", None)
    assert old.ids == tuple(ids[1:70])
    np.testing.assert_array_equal(old.present.sum(axis=1), [69, 0, 65])
    np.testing.assert_array_equal(old.used.sum(axis=1), [65, 0, 65])
    assert np.isnan(old.excess_mass[1]).all()
    np.testing.assert_allclose(old.excess_mass[0], old.excess_mass[2])
    np.testing.assert_allclose(old.current_mass[2], old.current_mass[0] * 0.5)
    assert old.excess_mass[0, 0] == sum(range(6, 71))
    assert old.fraction[0, 0] == 1
    evolving = mix.measure(grid, ids=ids[5:70][::-1], k=12)
    assert evolving.ids == tuple(ids[5:70][::-1])
    assert evolving.excess_mass[2, 0] == old.excess_mass[0, 0] / 2
    young = mix.measure(grid, formed=(0.4, 0.8), membership="available", k=12)
    assert young.ids == tuple(ids[70:])
    assert young.reasons == ("empty", "missing", None)
    assert np.isnan(young.excess_mass[:2]).all()
    assert young.excess_mass[2, 0] == sum(range(71, 100)) / 2
    small = mix.measure(grid, ids=ids[10:13], k=4)
    assert small.reasons == ("insufficient", "missing", "insufficient")
    assert np.isnan(small.excess_mass).all()


def test_no_silent_id_loss_or_duplication():
    ids, frames = timeline()
    mix = PhaseSpaceMixing(particle_trajectories(frames))
    with pytest.raises(ValueError, match="unique"):
        mix.measure([1], ids=[ids[9], ids[9]])
    with pytest.raises(ValueError, match="sample|query"):
        mix.measure([1], ids=[2**64 - 1])
    with pytest.raises(ValueError, match="reference"):
        mix.measure([1], membership="available", mass_reference=1)
    with pytest.raises(ValueError, match="unique"):
        PhaseSpaceMixing({1: ParticleSample([ids[0]] * 2, fields={"mass": "Msol"})(stars(ids))})


def test_change_uses_explicit_endpoints_and_rejects_gaps_or_reversed_epochs():
    ids, frames = timeline()
    h = PhaseSpaceMixing(frames).measure([0, 0.1, 2], k=16, ids=ids[5:70], metric=("1 kpc", "1 km s^-1"))
    assert h.k == 16 and h.kernel == "epanechnikov" and h.metric == (1.0, 1.0)
    direct = h.change(1, 3)
    assert direct.units == h.tracer_mass.units and direct[0] == -h.tracer_mass[0] / 2
    np.testing.assert_allclose(h.change(1, 3, normalized=True), h.fraction[2] - h.fraction[0])
    for a, b in ((1, 2), (1, 8), (3, 1), (True, 3)):
        with pytest.raises(ValueError):
            h.change(a, b)


def test_volume_dominance_follows_the_selected_weights_and_leaves_gaps_undefined():
    ids, frames = timeline()
    grid = [0, 0.01, 1.0, 1e20]
    hist = PhaseSpaceMixing(frames).measure(grid, ids=ids[5:70], mass_reference=1)
    direct = PhaseSpaceDensity()(stars(ids[5:70])).distribution(grid)
    assert hist.max_volume_fraction.shape == (3, 4)
    assert np.isnan(hist.max_volume_fraction[1]).all()
    assert np.isnan(hist.max_volume_fraction[:, -1]).all()
    for i in (0, 2):
        np.testing.assert_allclose(hist.max_volume_fraction[i], direct.max_volume_fraction)


def test_formation_is_measured_in_sample_units_and_checks_consistency():
    ids, frames = timeline()
    for frame in (frames[1], frames[3]):
        frame["fields"]["time"] = SimArray(np.asarray(frame["fields"]["aform"]) * 10, "Gyr")
    mix = PhaseSpaceMixing(frames)
    pop = mix.measure([0, 1], formed=("0 Myr", "4000 Myr"), formation_field="time")
    assert pop.ids == tuple(ids[1:70])
    assert pop.formation_field == "time"
    np.testing.assert_allclose(pop.formed.in_units("Gyr"), [0, 4])
    frames[3]["fields"]["time"][11] = 6.0
    with pytest.raises(ValueError, match="constant"):
        PhaseSpaceMixing(frames).measure([0], formed=(0, 4), formation_field="time")
    with pytest.raises(ValueError, match="formation field"):
        mix.measure([1], formed=(0, 4), formation_field="missing")


def test_masks_cannot_turn_invalid_epochs_into_apparent_mixing():
    ids, frames = timeline()
    frames[3]["velocity"][:] = 0.0
    result = PhaseSpaceMixing(frames).measure([0, 1], ids=ids[5:70])
    assert result.reasons == (None, "missing", "unresolved")
    assert result.resolved_mass[-1] == 0 and result.tracer_mass[-1] > 0
    assert np.isnan(result.excess_mass[-1]).all() and np.isnan(result.fraction[-1]).all()
    with pytest.raises(ValueError, match="unresolved"):
        result.change(1, 3)


def test_detached_study_timeline_keeps_receipts_and_gap_reasons(tmp_path):
    ids = [2**63 + i for i in range(48)]
    (tmp_path / "units.param").write_text("dKpcUnit = 1\ndMsolUnit = 1\nbComove = 0\n")

    def load(path):
        sim = pynbody.load(path)
        sim["iord"] = np.asarray(ids, dtype=np.uint64)
        return sim

    with Database(tmp_path / "db") as db:
        catalogues = {}
        for snap in (93, 95, 96, 99):
            sim = pynbody.new(dm=len(ids))
            sample = stars(ids)
            for field in ("pos", "vel", "mass"):
                sim[field] = sample[field].copy()
            sim.properties["time"] = 0.0
            path = str(tmp_path / f"snap_{snap}")
            sim.write(fmt=pynbody.snapshot.tipsy.TipsySnap, filename=path)
            sim = load(path)
            sim["grp"] = np.zeros(len(ids), dtype=int)
            obj = db.register(sim, simulation="box", snapshot=str(snap))
            cat = db.register_catalogue(obj, HaloNumberCatalogue(sim, array="grp"), name="halo", revision="A")
            catalogues[snap] = cat
            if snap in (93, 99):
                cat.halos[0].subhalos.register(8, particles=sim[:])
            elif snap == 95:
                cat.halos[0].subhalos.register(8)
        topology = {
            "SubhaloID": [1, 2, 3, 4, 5],
            "SnapNum": [99, 97, 96, 95, 93],
            "SubfindID": [8] * 5,
            "FirstProgenitorID": [2, 3, 4, 5, -1],
            "DescendantID": [-1, 1, 2, 3, 4],
        }
        tree = db.import_sublink(topology, name="branch", revision="v1", root=(99, 8), catalogues=catalogues)
        db.bind_loader("default", load)
        calc = ParticleSample(ids, fields={"mass": "Msol"})
        density = PhaseSpaceDensity(k=8)
        curve = PhaseSpaceDistribution([0, 1, 2], source=density)
        table = tree.study(calculations={"stars": calc, "density": density, "curve": curve}).run()
        receipt = table.timeline.cell((93, 8), "stars").ref
        table.save(tmp_path / "saved.json")
    restored = StudyTable.load(tmp_path / "saved.json")
    hist = PhaseSpaceMixing(restored, "stars").measure([0, 1, 2], k=8)
    assert hist.snapshots == (93, 95, 96, 97, 99)
    assert hist.reasons == (None, "unknown_membership", "unregistered_subhalo", "unbound_catalogue", None)
    assert hist.refs[0] == receipt and receipt is not None
    for i, snap in ((0, 93), (4, 99)):
        measured = restored.timeline.cell((snap, 8), "density").value
        stored = restored.timeline.cell((snap, 8), "curve").value
        np.testing.assert_allclose(stored.excess_mass, measured.distribution([0, 1, 2]).excess_mass)
        np.testing.assert_allclose(stored.excess_mass, hist.excess_mass[i])
        np.testing.assert_allclose(stored.max_volume_fraction, hist.max_volume_fraction[i])
    assert np.isnan(hist.excess_mass[1:4]).all()
    np.testing.assert_allclose(hist.excess_mass[0], hist.excess_mass[4])
