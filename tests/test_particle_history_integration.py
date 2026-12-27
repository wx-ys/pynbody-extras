"""Replay position-only and kinematic samples alongside gas and torque measurements."""

from dataclasses import replace

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray
from test_splashback import CLOCK, ORBIT, TIME

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import (
    GravitationalTorque,
    IonizationEquilibrium,
    ParticleSample,
    PhaseSpaceMixing,
    angular_momentum_budget,
    first_infall,
    orbit_environment,
    particle_trajectories,
    splashback_events,
    trajectory_environment,
)

PARTICLE_ID = 2**63 + 3


def _two_samples(include_velocity):
    query = ParticleSample([PARTICLE_ID], fields={"mass": "Msol"}, include_velocity=include_velocity)
    frames = {}
    for snapshot, speed in ((7, 0.0), (8, 4.0)):
        sim = pynbody.new(dm=1)
        sim["iord"] = np.array([PARTICLE_ID], dtype=np.uint64)
        sim["pos"] = SimArray([[3.0, 0.0, 0.0]], "kpc")
        if include_velocity:
            sim["vel"] = SimArray([[0.0, speed, 0.0]], "km s^-1")
        else:
            del sim["vel"]
        sim["mass"] = SimArray([2.0], "Msol")
        frames[snapshot] = query(sim.dm)
        assert (frames[snapshot]["velocity"] is not None) == include_velocity
    return frames


@pytest.mark.parametrize(
    "consume",
    [
        pytest.param(lambda t: t.recycling_events(2), id="recycling"),
        pytest.param(lambda t: first_infall(t, 2, times_gyr={7: 1, 8: 2}), id="infall"),
        pytest.param(lambda t: splashback_events(t, 2, times_gyr={7: 1, 8: 2}), id="passage"),
        pytest.param(lambda t: trajectory_environment(t, {}), id="gas"),
        pytest.param(lambda t: orbit_environment(t, {}, 2), id="orbit"),
        pytest.param(PhaseSpaceMixing, id="mixing"),
        pytest.param(lambda t: angular_momentum_budget(t, [0, 2]), id="budget"),
    ],
)
def test_detached_histories_agree_on_query_axes_and_coverage(consume):
    tracks = particle_trajectories(_two_samples(True))
    # A numeric mask can select different rows under integer advanced indexing.
    # A gap with present rows can silently enter a measured cohort.
    for error, change in (
        ("presence mask", dict(present=tracks.present.astype(int))),
        ("presence mask", dict(present=np.ma.array(tracks.present, mask=[[False], [True]]))),
        ("present", dict(reasons=("missing", None))),
        ("snapshot", dict(snapshots=(8, 7))),
        ("reference", dict(refs=(None,))),
        ("ids", dict(ids=(float(PARTICLE_ID),))),
        ("mass", dict(fields={"mass": tracks.fields["mass"][:1]})),
        ("position", dict(position=np.ma.array(tracks.position, mask=True))),
    ):
        with pytest.raises(ValueError, match=error):
            consume(replace(tracks, **change))


def test_budget_samples_each_mapping_only_once():
    class Observations(dict):
        projections = 0

        def items(self):
            self.projections += 1
            return super().items()

    samples = Observations(_two_samples(True))
    result = angular_momentum_budget(samples, [0, 2], ids=[PARTICLE_ID])
    assert samples.projections == 1
    np.testing.assert_array_equal(result.delta.in_units("Msol kpc km s^-1"), [[0, 0, 24]])


def test_stacking_converts_single_precision_mass_in_double_precision():
    frames = _two_samples(True)
    frames[7]["fields"]["mass"] = SimArray([2.], "kg")
    raw = SimArray(np.array([1e10], dtype=np.float32), "Msol")
    frames[8]["fields"]["mass"] = raw
    with np.errstate(over="raise"):
        mass = particle_trajectories(frames).fields["mass"]
    assert float(mass[1, 0]) == pytest.approx(1e10 * raw.units.ratio("kg"), rel=1e-15)


@pytest.mark.parametrize("as_tracks", [True, False], ids=["trajectories", "sample-mapping"])
@pytest.mark.parametrize("include_velocity", [False, True], ids=["position-only", "with-velocity"])
def test_budget_requires_measured_velocity_for_each_input_form(as_tracks, include_velocity):
    frames = _two_samples(include_velocity)
    tracks = particle_trajectories(frames)
    assert tracks.ids == (PARTICLE_ID,) and tracks.snapshots == (7, 8)
    np.testing.assert_array_equal(tracks.present, [[True], [True]])
    np.testing.assert_array_equal(tracks.fields["mass"], [[2.0], [2.0]])
    source = tracks if as_tracks else frames
    if not include_velocity:
        assert tracks.velocity is None
        with pytest.raises(ValueError, match="velocity.*include_velocity=True"):
            angular_momentum_budget(source, times=[0, 2], ids=[PARTICLE_ID])
    else:
        assert tracks.velocity is not None
        np.testing.assert_array_equal(tracks.velocity[:, 0, 1], [0, 4])
        result = angular_momentum_budget(source, times=[0, 2], ids=[PARTICLE_ID])
        assert result.valid.tolist() == [True]
        np.testing.assert_array_equal(result.delta.in_units("Msol kpc km s^-1"), [[0, 0, 24]])


def test_budget_checks_all_required_trajectory_fields_before_reading_epochs():
    tracks = particle_trajectories(_two_samples(True))
    assert tracks.velocity is not None
    for name, changes in (
        ("mass", {"fields": {}}),
        ("mass", {"fields": {"mass": tracks.fields["mass"][:1]}}),
        ("presence mask", {"present": tracks.present.astype(int)}),
        ("position", {"position": None}),
        ("velocity", {"velocity": tracks.velocity[:1]}),
        ("velocity", {"velocity": tracks.velocity.tolist()}),
        ("position", {"position": tracks.position.tolist()}),
        ("mass", {"fields": {"mass": tracks.fields["mass"].tolist()}}),
    ):
        with pytest.raises(ValueError, match=name):
            angular_momentum_budget(replace(tracks, **changes), [0, 2], ids=[PARTICLE_ID])


@pytest.mark.parametrize("as_tracks", [True, False], ids=["trajectories", "sample-mapping"])
def test_budget_rejects_unknown_presence_instead_of_counting_the_particle(as_tracks):
    frames = _two_samples(True)
    if as_tracks:
        tracks = particle_trajectories(frames)
        source = replace(tracks, present=np.ma.array(tracks.present, mask=[[False], [True]]))
    else:
        frames[8]["present"] = np.ma.array(frames[8]["present"], mask=True)
        source = frames
    with pytest.raises(ValueError, match="presence mask"):
        angular_momentum_budget(source, [0, 2], ids=[PARTICLE_ID])


@pytest.mark.parametrize(
    "changes", [{"snapshots": (8, 7)}, {"snapshots": (7, 7)}, {"reasons": (None,)}, {"refs": (None,)}]
)
def test_budget_requires_ordered_epochs_with_matching_status_and_references(changes):
    tracks = particle_trajectories(_two_samples(True))
    with pytest.raises(ValueError, match="snapshot"):
        angular_momentum_budget(replace(tracks, **changes), [0, 2], ids=[PARTICLE_ID])


@pytest.mark.parametrize("snapshot", [-1, 7.0, False])
def test_budget_requires_nonnegative_integer_snapshot_numbers_for_both_inputs(snapshot):
    frames = _two_samples(True)
    tracks = particle_trajectories(frames)
    for source in (replace(tracks, snapshots=(snapshot, 8)), {snapshot: frames[7], 8: frames[8]}):
        with pytest.raises(ValueError, match="(?i)snapshot"):
            angular_momentum_budget(source, [0, 2])


@pytest.mark.parametrize(
    "name, changes",
    [
        ("snapshot", {"snapshots": None}),
        ("ids", {"ids": None}),
        ("id_field", {"id_field": None}),
        ("mass", {"fields": ["mass"]}),
        ("status", {"reasons": 17}),
        ("status", {"reasons": (None, 1)}),
        ("reference", {"refs": ("missing", None)}),
    ],
)
def test_budget_rejects_malformed_trajectory_metadata_before_indexing(name, changes):
    tracks = particle_trajectories(_two_samples(True))
    with pytest.raises(ValueError, match=name):
        angular_momentum_budget(replace(tracks, **changes), [0, 2])


def test_replayed_mixed_pipeline_keeps_position_only_and_kinematic_samples_distinct():
    require_native()
    particle_id = 2**63 + 1
    dm = FamilyFilter("dm")
    mass = {"mass": "Msol"}
    plan = Pipeline(
        {
            "orbit": ParticleSample([particle_id], fields=mass, include_velocity=False).filter(dm),
            "motion": ParticleSample([particle_id], fields=mass).filter(dm),
            "force": GravitationalTorque({"gas": "gas"}, target=dm, method="direct", softening=0.1, id_field="iord"),
            "ions": IonizationEquilibrium(0.7, photo_rate=1e-13).filter(FamilyFilter("gas")),
        }
    )
    replay = CalculatorBase.from_key(plan.signature_key)
    assert replay.signature_key == plan.signature_key
    frames = {}
    for i, x in enumerate(ORBIT):
        sim = pynbody.new(dm=1, gas=1, order="dm,gas")
        sim["iord"] = np.array([particle_id, 42], dtype=np.uint64)
        sim["pos"] = SimArray([[x, 0, 0], [0, 1.0, 0]], "kpc")
        sim["vel"] = SimArray([[0.0, 4, 0], [0, 0, 0]], "km s^-1")
        sim["mass"] = SimArray([2.0, 3.0], "Msol")
        sim.gas["temp"] = SimArray([1e4], "K")
        sim.gas["rho"] = SimArray([1e-25], "g cm^-3")
        result = frames[i] = replay(sim)
        gas = result["ions"]
        np.testing.assert_allclose(gas["nHI"] + gas["nHII"], gas["nH"])
        assert result["force"].ids.tolist() == [particle_id]
        assert np.sign(result["force"].total[0, 2]) == np.sign(x)

    orbit = particle_trajectories({i: frame["orbit"] for i, frame in frames.items()})
    assert orbit.velocity is None
    events = splashback_events(orbit, 10, times_gyr=CLOCK, coverage_kpc=20, max_step_gyr=1.2)
    assert events.ids == (particle_id,)
    assert events.apocentre_radius.in_units("kpc")[0] == pytest.approx(12)
    assert events.apocentre_time.in_units("Gyr")[0] == pytest.approx(7.25)
    for column in ("motion", "force"):
        budget = angular_momentum_budget({i: frame[column] for i, frame in frames.items()}, times=SimArray(TIME, "Gyr"))
        assert budget.valid.all()
        np.testing.assert_allclose(budget.angular_momentum.in_units("Msol kpc km s^-1")[:, 2], 8 * ORBIT)
