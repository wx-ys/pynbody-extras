"""Independent time derivatives, identity, common axes and pinned virial observations."""

import json

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_branch_study import branch

from pynbodyext import Database, StudyTable
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.kernels.orbit_units import ACCELERATION, KPC_PER_MYR
from pynbodyext.properties import (
    GravitationalTorque,
    ParticleSample,
    PotentialExpansion,
    TensorVirial,
    particle_trajectories,
    tensor_virial,
    virial_history,
)

T = np.array([0.0, 0.15, 0.26, 0.5, 0.76, 0.9, 1.2])
IDS = [2**63 + 3, 40, 2**63 + 4]
M = [1, 3, 7]
X = np.array([[2.0, 0, 0], [0.0, 1.0, 1.0], [-1.0, 0.0, 0.0]])
V = np.array([[0.0, 2, 0], [1.0, -1.0, 1.0], [2.0, 0, 0]])
A = np.array([[2.0, 1, 0], [0.0, 2.0, 0], [-1.0, 0.0, 0.0]])


def clock(t=T):
    return dict(enumerate(t / (1000 * KPC_PER_MYR)))


IDENTITY = np.eye(3)


def state(t, *, basis=IDENTITY, order=(0, 1, 2), mass=M, ids=IDS, **kwargs):
    x = X + t * V + 0.5 * t**2 * A
    v = V + t * A
    return tensor_virial(
        *[value[list(order)] @ basis.T for value in (x, v)],
        np.array(mass)[list(order)],
        A[list(order)] @ basis.T,
        ids=[ids[k] for k in order],
        **kwargs,
    )


def rotation(t):
    return np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]])


def test_quartic_moments_on_unequal_clock_in_known_axes():
    basis = np.stack([rotation(t * 4) for t in T])
    frames = {i: state(t, basis=basis[i], order=np.roll(np.arange(3), i)) for i, t in enumerate(T)}
    h = virial_history(frames, clock(), basis=basis)
    np.testing.assert_array_equal(h.valid, [False, True, True, True, True, True, False])
    np.testing.assert_array_equal(h.stencil_size, [0, 3, 5, 5, 5, 3, 0])
    assert h.cohort_valid.all() and h.ids == tuple(IDS)
    np.testing.assert_allclose(h.lhs, h.I_ddot / 2, equal_nan=True)
    np.testing.assert_allclose(
        h.comparison_scale, np.asarray(h.scale) + np.linalg.norm(np.asarray(h.lhs), axis=(1, 2)), equal_nan=True
    )
    assert np.isnan(h.I_ddot_error[:2]).all() and np.all(h.I_ddot_error[3] >= 0)
    assert np.isnan(h.I_ddot[-1]).all()
    for i in range(2, 5):
        direct = state(T[i])
        np.testing.assert_allclose(h.I[i], direct.I, atol=1e-13)
        np.testing.assert_allclose(h.I_dot_numeric[i], direct.I_dot, atol=1e-12)
        np.testing.assert_allclose(h.I_ddot[i], 2 * np.asarray(direct.residual), atol=3e-12)
        np.testing.assert_allclose(h.I_ddot_from_rate[i], h.I_ddot[i], atol=3e-12)
        np.testing.assert_allclose(h.W[i], direct.W, atol=1e-13)
        assert h.relative_residual[i] < 1e-12
    # The alignment must be undone, or a changing coordinate system contaminates the derivative.
    assert virial_history(frames, clock()).relative_residual[3] > 0.1
    with pytest.raises(ValueError, match="orthonormal"):
        virial_history(frames, clock(), basis=np.diag([1, 1, -1]))
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(json.loads(json.dumps(codec.encode(h))))
    assert saved.ids == tuple(IDS)
    np.testing.assert_array_equal(saved.valid, h.valid)
    np.testing.assert_allclose(saved.I_ddot.in_units("Msol km^2 s^-2"), h.I_ddot, equal_nan=True)


def test_rigid_bar_convergence_with_nonzero_material_rhs():
    def estimate(step):
        times = step * np.array([-2, -1, 0, 1, 2])
        frames = {}
        for i, t in enumerate(times):
            pos = np.array([[-2.0, 0, 0], [2.0, 0, 0]]) @ rotation(t)
            vel = np.cross([0, 0, 1.0], pos)
            frames[i] = tensor_virial(pos, vel, [1, 1], -pos, ids=[1, 2])
        out = virial_history(frames, clock(times - times[0]))
        np.testing.assert_allclose(out.rhs[2], np.diag([-8, 8, 0]))
        assert out.valid[2] and out.I_ddot_error[2, 0, 0] > 0
        return out.relative_residual[2]

    assert 14 < estimate(0.2) / estimate(0.1) < 17


@pytest.mark.parametrize("kind", ["gap", "loss", "replacement", "swap_masses", "new"])
def test_gaps_membership_and_individual_mass_changes(kind):
    frames = {i: state(t) for i, t in enumerate(T)}
    times = clock()
    if kind == "gap":
        frames[3] = None
        del times[3]
    elif kind == "loss":
        frames[3] = state(T[3], order=(0, 1))
    elif kind == "replacement":
        frames[3] = state(T[3], ids=[*IDS[:2], 2**63 + 5])
    elif kind == "swap_masses":
        frames[3] = state(T[3], mass=[3, 1, 7])
    else:
        frames[0] = state(T[0], order=(0, 1))
    result = virial_history(frames, times)
    assert not result.valid[2:5].any() and np.isnan(result.residual[2:5]).all()
    if kind == "gap":
        assert result.reasons[3] == "missing" and result.count[3] == -1
    elif kind == "swap_masses":
        assert result.mass[3] == result.mass[0]
        assert result.changed_mass_count[3] == 2 and result.absolute_mass_change[3] == 4
    elif kind == "new":
        assert result.extra_count[1] == 1 and result.missing_count[1] == 0
    else:
        assert result.missing_count[3] == 1 and result.coverage[3] == pytest.approx(2 / 3)
        assert result.extra_count[3] == (kind == "replacement")


def test_breaks_do_not_remove_endpoint_data_or_bridge_unresolved_cadence():
    frames = {i: state(t) for i, t in enumerate(T)}
    out = virial_history(frames, clock(), max_step_gyr=0.2)
    assert out.breaks[3] and out.breaks[4] and not out.valid[2:5].any()
    assert np.isfinite(out.I[3]).all()
    del frames[3]
    out = virial_history(frames, clock(), max_snapshot_gap=1)
    assert out.reasons[3] == "snapshot_gap" and out.stencil_size[4] == 3
    with pytest.raises(ValueError, match="increasing"):
        virial_history(frames, dict.fromkeys(frames, 1))
    h = virial_history({0: state(0), 1: state(1e-14), 2: state(1)}, clock(np.array([0, 1e-14, 1])))
    assert not h.derivative_valid.any()


def test_inertial_boost_or_observer_mismatch():
    frames = {i: state(t, frame="inertial", center=[t, 0, 0], frame_velocity=[1, 0, 0]) for i, t in enumerate(T)}
    assert virial_history(frames, clock()).relative_residual[3] < 1e-12
    frames[2] = state(T[2], frame="inertial")
    with pytest.raises(ValueError, match="boost"):
        virial_history(frames, clock())
    frames[0] = state(0, frame="rotating", omega=[0, 0, 1])
    with pytest.raises(ValueError, match="inertial"):
        virial_history(frames, clock())


def sample(t):
    s = pynbody.new(dm=3)
    s["pos"] = SimArray(X + t * V + t**2 * A / 2, "kpc")
    s["mass"] = SimArray(M, "Msol")
    s["vel"] = SimArray(V + t * A, "km s^-1")
    s["iord"] = np.array(IDS, dtype=np.uint64)
    for i, field in enumerate(("ax", "ay", "az")):
        s[field] = SimArray(A[:, i], ACCELERATION)
    return s


def test_particle_sample_and_detached_tracks_with_or_without_forces():
    fields = {"mass": "Msol", **dict.fromkeys(("ax", "ay", "az"), ACCELERATION)}
    measure = ParticleSample(IDS, fields=fields)
    rows = {i: measure(sample(t)) for i, t in enumerate(T)}
    tracks = particle_trajectories(rows)
    kinematic = virial_history(tracks, clock())
    assert kinematic.derivative_valid[3] and not kinematic.valid.any()
    assert np.isnan(kinematic.rhs).all()
    measured = virial_history(rows, clock(), acceleration_fields=("ax", "ay", "az"))
    assert measured.relative_residual[3] < 1e-12
    np.testing.assert_allclose(measured.I_ddot[3], kinematic.I_ddot[3])
    rows[0] = measure(sample(0)[:2])
    with pytest.warns(UserWarning, match="no particles"):
        rows[3] = measure(sample(T[3])[:0])
    h = virial_history(rows, clock())
    assert h.missing_count[0] == 1 and h.missing_count[3] == 3
    assert not h.derivative_valid[1:5].any()
    bad = ParticleSample(IDS, fields=fields, include_velocity=False)
    with pytest.raises(ValueError, match="velocity"):
        virial_history({0: bad(sample(0))}, clock())


def test_branch_study_receipts_torque_and_persisted_gaps(tmp_path):
    def loader(path):
        s = pynbody.load(path)
        s["eps"] = SimArray(np.zeros(len(s)), "kpc")
        s["phi"] = SimArray(np.zeros(len(s)), "km^2 s^-2")
        s["iord"] = np.arange(len(s), dtype=np.uint64) + np.uint64(2**63)
        return s

    model = {"model": PotentialExpansion(nmax=0, lmax=0, scale_radius=1.0)}
    plans = {"v": TensorVirial(model, id_field="iord"), "t": GravitationalTorque(model, id_field="iord")}
    with Database(tmp_path / "study.sqlite") as db:
        tree = branch(db, tmp_path)
        db.bind_loader("default", loader)
        table = tree.study(calculations=plans).run()
        ref = table.timeline.cell((93, 8), "v").ref
        table.save(tmp_path / "history.json")
    saved = StudyTable.load(tmp_path / "history.json")
    times = {93: 1, 99: 2}
    h = virial_history(saved, times, label="v")
    other = virial_history(saved, times, label="t")
    assert h.receipts[0] == ref.as_dict()
    assert h.snapshots == (93, 95, 96, 97, 99)
    assert h.reasons == (None, "unknown_membership", "unregistered_subhalo", "unbound_catalogue", None)
    assert not h.valid.any() and h.ids == (2**63, 2**63 + 1)
    np.testing.assert_allclose(h.W, other.W, equal_nan=True)
