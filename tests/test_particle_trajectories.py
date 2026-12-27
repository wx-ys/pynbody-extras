"""Particle measurements, sampled aperture crossings and detached timelines."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit, UnitsException
from test_branch_study import branch

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParamSum, ParticleSample, particle_trajectories
from pynbodyext.transforms import ShiftPosTo


def snapshot(radius, *, ids=(7, 5)):
    sim = pynbody.new(gas=2, dm=1)
    sim["pos"] = SimArray([[radius, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]], "kpc")
    sim["vel"] = SimArray([[3.0, 4.0, 0.0], [-5.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "km s^-1")
    sim["mass"] = SimArray([1.0, 2.0, 3.0], "Msol")
    sim.gas["iord"] = np.array(ids, dtype=np.uint64)
    sim.gas["temp"] = SimArray([1e4, 1e6], "K")
    return sim


def test_sample_is_exact_ordered_and_portable_in_the_observed_frame():
    high = 2**64 - 1
    sim = snapshot(4, ids=(high, 0))
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"].units = "kpc a h^-1"
    sim["mass"].units = "Msol h^-1"
    before = sim["pos"].copy()
    ids = np.array([0, high, high - 1, high], dtype=np.uint64)
    sample = ParticleSample(ids, fields={"temp": "K", "mass": "Msol"}).filter(FamilyFilter("gas"))
    # Pipeline owns the lifetime of the reversible shift.
    calc = Pipeline({"sample": sample.transform(ShiftPosTo(np.array([1.0, 0.0, 0.0])))})
    rebuilt = CalculatorBase.from_key(calc.signature_key)
    store = InMemoryResultStore()
    first = calc.run(sim, store=store)
    replay = rebuilt.run(sim, store=store)
    assert replay.from_store and replay.store_ref == first.store_ref
    data = replay.value["sample"]
    assert data["ids"] == (0, high, high - 1, high)
    np.testing.assert_array_equal(data["present"], [True, True, False, True])
    np.testing.assert_array_equal(data["position"].in_units("kpc")[:, 0], [-2, 6, np.nan, 6])
    np.testing.assert_array_equal(data["velocity"].in_units("km s^-1")[:, 0], [-5, 3, np.nan, 3])
    np.testing.assert_array_equal(data["fields"]["mass"].in_units("Msol"), [8, 4, np.nan, 4])
    np.testing.assert_array_equal(data["fields"]["temp"], [1e6, 1e4, np.nan, 1e4])
    np.testing.assert_array_equal(sim["pos"], before)
    np.testing.assert_array_equal(ids, np.array([0, high, high - 1, high], dtype=np.uint64))


def test_long_numpy_query_and_lists_have_a_common_rebuildable_key():
    ids = [0, 2**63 + 7, *range(1, 32)]
    array = np.array(ids, dtype=np.uint64)
    calc = ParticleSample(array)
    array[0] = 99
    assert calc.signature_key == ParticleSample(ids).signature_key
    data = CalculatorBase.from_key(calc.signature_key)(snapshot(1, ids=(0, 2**63 + 7)).gas)
    assert data["ids"] == tuple(ids)
    assert data["present"].sum() == 2


def test_tracer_id_scalar_fields_and_empty_views_need_no_derived_arrays(monkeypatch):
    sim = snapshot(1)
    sim.gas["tracer"] = np.array([-3, 100], dtype=int)
    sim.gas["weight"] = np.array([0.25, 0.75])
    monkeypatch.setattr(sim, "_derive_array", lambda *args: pytest.fail("unexpected field derivation"))
    sample = ParticleSample([100, -3], id_field="tracer", fields={"weight": "1"})
    observed = sample(sim.gas)
    with pytest.warns(UserWarning, match="no particles"):
        empty = sample(sim.gas[:0])
    tracks = particle_trajectories({0: empty, 1: observed})
    assert tracks.id_field == "tracer"
    assert not tracks.present[0].any()
    np.testing.assert_array_equal(tracks.fields["weight"], [[np.nan, np.nan], [0.75, 0.25]])
    with pytest.raises(KeyError, match="unavailable"):
        ParticleSample([7], fields={"unavailable": "K"})(sim.gas)
    assert not sim.lazy_derive_off


def test_tracks_keep_missing_snapshots_particles_repeated_queries_and_physical_units():
    calc = ParticleSample([7, 5, 7], fields={"mass": "Msol"})
    late = snapshot(5, ids=(8, 5)).gas
    late["pos"].convert_units("pc")
    tracks = particle_trajectories({3: calc(late), 1: calc(snapshot(2).gas), 2: None})
    assert tracks.snapshots == (1, 2, 3)
    assert tracks.ids == (7, 5, 7)
    assert tracks.reasons == (None, "missing", None)
    assert tracks.refs == (None,) * 3
    np.testing.assert_array_equal(tracks.present, [[1, 1, 1], [0, 0, 0], [0, 1, 0]])
    assert tracks.position.shape == tracks.velocity.shape == (3, 3, 3)
    assert tracks.position.units == Unit("kpc")
    assert tracks.velocity.units == Unit("km s^-1")
    assert np.isnan(tracks.position[~tracks.present]).all()
    np.testing.assert_allclose(tracks.position[2, 1], [0, 1, 0])
    np.testing.assert_array_equal(tracks.fields["mass"][:, 0], [1, np.nan, np.nan])


def history(radii):
    sample = ParticleSample([7, 5])
    return particle_trajectories(
        {s: None if r is None else sample(snapshot(r).gas) for s, r in enumerate(radii, start=1)}
    )


def test_multiple_crossings_keep_both_time_brackets_and_right_censoring():
    tracks = history([1, 2, 3, 1, 3, 1, 4])
    events = tracks.recycling_events(radius_kpc=2, times_gyr=dict(enumerate([0, 1, 3, 6, 7, 8, 10], 1)))
    assert [(e.particle_id, e.query_index) for e in events] == [(7, 0)] * 3
    assert [e.ejection for e in events] == [(1, 2), (4, 5), (6, 7)]
    assert [e.return_interval for e in events] == [(3, 4), (5, 6), None]
    assert [e.duration_bounds_gyr for e in events] == [(2, 6), (0, 2), None]
    assert [e.reason for e in events] == [None, None, "not_returned"]


def test_moving_aperture_and_missing_samples_do_not_invent_crossings():
    tracks = history([2, 2, 2])
    assert not tracks.recycling_events(2)
    (event,) = tracks.recycling_events({1: 3, 2: 2, 3: 3})
    assert event.ejection == (1, 2) and event.return_interval == (2, 3)
    assert event.duration_bounds_gyr is None
    assert not history([1, None, 3, 1]).recycling_events(2)
    events = history([1, 3, None, 1, 3, 1]).recycling_events(2)
    assert [(e.reason, e.return_interval) for e in events] == [("missing", None), (None, (5, 6))]


def test_gaps_do_not_require_unobserved_apertures_and_input_units_can_change():
    tracks = history([None, 1, 3, 1])
    tracks.position.convert_units("pc")
    (event,) = tracks.recycling_events({2: 2, 3: 2, 4: 2}, times_gyr={2: 1, 3: 2, 4: 3})
    assert event.ejection == (2, 3)
    assert event.return_interval == (3, 4)
    assert event.duration_bounds_gyr == (0, 2)


def test_loss_of_membership_and_sparse_outputs_are_not_observed_returns():
    calc = ParticleSample([7, 7])
    inside, outside = calc(snapshot(1).gas), calc(snapshot(3).gas)
    absent = calc(snapshot(3).gas[[1]])
    unknown = particle_trajectories({1: inside, 2: outside, 3: absent, 4: inside})
    both = unknown.recycling_events(2)
    assert [(e.query_index, e.reason) for e in both] == [(0, "particle_missing"), (1, "particle_missing")]
    assert all(e.return_interval is None for e in both)
    sparse = particle_trajectories({1: inside, 2: outside, 4: inside})
    assert sparse.recycling_events(2)[0].reason == "snapshot_gap"
    assert sparse.recycling_events(2, max_snapshot_gap=2)[0].return_interval == (2, 4)


def test_detached_branch_preserves_receipts_and_gap_reasons(tmp_path):
    def load_with_ids(path):
        sim = pynbody.load(path)
        sim["iord"] = np.arange(len(sim), dtype=int)
        return sim

    with Database(tmp_path / "measurements.sqlite") as db:
        tree = branch(db, tmp_path)
        db.bind_loader("default", load_with_ids)
        table = tree.study(calculations={"gas": ParticleSample([1, 3, 2**64 - 1]), "mass": ParamSum("mass")}).run()
        receipt = table.timeline.cell((93, 8), "gas").ref
        table.save(tmp_path / "history.json")
    restored = StudyTable.load(tmp_path / "history.json")
    tracks = particle_trajectories(restored, "gas")
    assert tracks.ids[-1] == 2**64 - 1
    assert tracks.snapshots == (93, 95, 96, 97, 99)
    assert tracks.reasons == (None, "unknown_membership", "unregistered_subhalo", "unbound_catalogue", None)
    assert tracks.refs[0] == receipt and receipt is not None
    np.testing.assert_array_equal(tracks.present[:, 0], [True, False, False, False, True])
    assert not tracks.present[:, 1].any()
    filtered = restored.where(lambda row: row.object == restored.objects[0])
    assert particle_trajectories(filtered, "gas").reasons[0] == "filtered_out"
    with pytest.raises(ValueError, match="ParticleSample"):
        particle_trajectories(restored, "mass")


@pytest.mark.parametrize("bad", [[True], [1.0], [[1]], np.ma.array([1], mask=[True])])
def test_no_lossy_ids(bad):
    with pytest.raises(ValueError, match="integer"):
        ParticleSample(bad)


def test_duplicate_reference_id():
    with pytest.raises(ValueError, match="unique"):
        ParticleSample([7])(snapshot(1, ids=(7, 7)).gas)


def test_invalid_samples_and_incompatible_frames():
    gas = snapshot(2).gas
    with pytest.raises(UnitsException):
        ParticleSample([7], fields={"temp": "kpc"})(gas)
    with pytest.raises(ValueError, match="scalar"):
        ParticleSample([7], fields={"vel": "km s^-1"})(gas)
    with pytest.raises(ValueError, match="sample"):
        particle_trajectories({1: None})
    good = ParticleSample([7, 5])(gas)
    for wrong in (ParticleSample([5, 7])(gas), {**good, "id_field": "other"}, {**good, "present": [1, 0]}):
        with pytest.raises(ValueError):
            particle_trajectories({1: good, 2: wrong})
    for corrupt in ({"fields": None}, {"fields": {"temp": np.array([5, 6])}}, {"id_field": ""}):
        with pytest.raises(ValueError, match="ParticleSample"):
            particle_trajectories({1: {**good, **corrupt}})
    gas["pos"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ParticleSample([7])(gas)


@pytest.mark.parametrize("radius", [0, True, -1, np.inf, {1: 2}])
def test_invalid_physical_apertures(radius):
    with pytest.raises(ValueError, match="radius_kpc"):
        history([1, 2]).recycling_events(radius)


@pytest.mark.parametrize("times", [{1: 1}, {1: 1, 2: 0}, {1: 1, 2: 1}, {1: 1, 2: np.nan}])
def test_times_must_increase(times):
    with pytest.raises(ValueError, match="times_gyr"):
        history([1, 2]).recycling_events(2, times_gyr=times)


def test_gadget_particle_sample_preserves_indexed_family_order(subfind):
    gas = subfind.gas[np.arange(0, 1024, 2)]
    ids = np.asarray(gas["iord"])
    rows = [7, 2, 7]
    data = ParticleSample(ids[rows], fields={"mass": "Msol"})(gas)
    assert data["present"].all()
    np.testing.assert_allclose(data["position"], np.asarray(gas["pos"].in_units("kpc"))[rows], rtol=1e-6)
    np.testing.assert_allclose(data["velocity"], np.asarray(gas["vel"].in_units("km s^-1"))[rows], rtol=1e-6)
    np.testing.assert_allclose(data["fields"]["mass"], np.asarray(gas["mass"].in_units("Msol"))[rows], rtol=1e-6)


def test_recycling_is_invariant_at_aperture_boundary():
    tracks = history([0, 10, 0])
    (event,) = tracks.recycling_events(10)
    tracks.position.convert_units("pc")
    assert tracks.recycling_events(10) == (event,)


def test_recycling_converts_radius_and_clock_before_comparing_and_keeps_explicit_gaps():
    from pynbodyext.properties import first_infall

    tracks = history([None, 1, 3, 1])
    tracks.position.convert_units("pc")
    radius = {2: SimArray(2000.0, "pc"), 3: "2 kpc", 4: 2}
    times = {2: 0, 3: SimArray(1000.0, "Myr"), 4: 2}
    (event,) = tracks.recycling_events(radius, times_gyr=times)
    assert event.ejection == (2, 3) and event.return_interval == (3, 4)
    assert event.duration_bounds_gyr == pytest.approx((0, 2))
    shifted = {2: -1., 3: 0., 4: 1.}
    assert tracks.recycling_events(2, times_gyr=shifted) == (event,)
    # First infall stays censored even when a later cycle is completely observed.
    assert first_infall(tracks, radius, times_gyr=times)[0].outer.reason == "missing"
    with pytest.raises(ValueError, match="radius_kpc"):
        tracks.recycling_events("1 Myr")


def test_recycling_rejects_unmeasured_distance_before_classifying_crossings():
    tracks = history([1, 1, 1])
    tracks.position[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        tracks.recycling_events(2)


def test_masked_presence_cannot_create_a_crossing():
    frame = ParticleSample([7])(snapshot(1).gas)
    frame["present"] = np.ma.array([True], mask=True)
    with pytest.raises(ValueError, match="presence"):
        particle_trajectories({1: frame})
