"""Finite-interval budgets should reveal missing physics and preserve units."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.properties import (
    AngularMomentumBudget,
    ParticleSample,
    angular_momentum_budget,
    angular_momentum_flux,
    particle_trajectories,
    triangular_surface,
)

L = "Msol kpc km s^-1"
TORQUE = "Msol km^2 s^-2"


def sample(mass, speed, ids=(1,), x=1):
    sim = pynbody.new(star=len(ids))
    sim["pos"] = SimArray(np.tile([float(x), 0, 0], (len(ids), 1)), "kpc")
    sim["vel"] = SimArray(np.tile([0, float(speed), 0], (len(ids), 1)), "km s^-1")
    sim["mass"] = SimArray(np.broadcast_to(float(mass), (len(ids),)).copy(), "Msol")
    sim["iord"] = np.array(ids, dtype="uint64")
    return ParticleSample([1, 2], fields={"mass": "Msol"})(sim)


def test_mass_and_kick_separated_by_product_rule():
    tracks = particle_trajectories({7: sample(1, 2), 8: sample(3, 4)})
    result = angular_momentum_budget(tracks, times=[0, 2], ids=[1], impulses={"gravity": SimArray([[0, 0, 3]], L)})
    assert isinstance(result, AngularMomentumBudget)
    np.testing.assert_allclose(result.delta.in_units(L), [[0, 0, 10]])
    np.testing.assert_allclose(result.mass_change.in_units(L), [[0, 0, 6]])
    np.testing.assert_allclose(result.residual.in_units(L), [[0, 0, 1]])
    np.testing.assert_allclose(result.relative_residual, [1 / (10 + 6 + 3)])
    assert not hasattr(result.relative_residual, "units")
    assert "feedback" not in result.impulses


def test_surface_carries_relative_specific_angular_momentum_and_traction():
    mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    f = angular_momentum_flux(
        mesh,
        SimArray([1, 0, 3], "km s^-1"),
        SimArray(2, "Msol kpc^-3"),
        pressure=SimArray(4, TORQUE + " kpc^-3"),
        surface_velocity=SimArray([0, 0, 2], "km s^-1"),
    )
    r = [2 / 3, 1 / 3, 0]
    np.testing.assert_allclose(f["angular_momentum"]["net"].in_units(TORQUE), 2 * np.cross(r, [1, 0, 3]))
    np.testing.assert_allclose(f["pressure_torque"]["net"].in_units(TORQUE), np.cross(r, [0, 0, -4]))
    assert not f["closed"]


def test_eulerian_member_swap_and_missing_id_have_different_meanings():
    tracks = particle_trajectories({0: sample(1, 2), 1: sample(2, 3, ids=(2,))})
    volume = angular_momentum_budget(tracks, times=[0, 1], mode="eulerian")
    np.testing.assert_allclose(volume.delta, [[0, 0, 4]])
    np.testing.assert_allclose(volume.terms["boundary"], volume.delta)
    np.testing.assert_allclose(volume.residual, 0)
    assert volume.entered.tolist() == volume.exited.tolist() == [1]
    cohort = angular_momentum_budget(tracks, times=[0, 1], ids=[1])
    assert not cohort.valid[0] and np.isnan(cohort.residual[0]).all()
    assert cohort.coverage.tolist() == [1, 0]


def test_gap_invalidates_both_neighbours():
    tracks = particle_trajectories({0: sample(1, 2), 1: None, 3: sample(1, 3), 4: sample(1, 4)})
    result = angular_momentum_budget(tracks, times={0: 0, 1: 0.1, 3: 0.25, 4: 1.0}, ids=[1])
    assert result.valid.tolist() == [False, False, True]
    assert np.isnan(result.residual[:2]).all()
    assert result.reasons[1] == "missing"
    np.testing.assert_allclose(result.residual[-1], [0, 0, 1])


def test_trapezoids_are_replaced_only_by_recorded_channels():
    tracks = particle_trajectories({0: sample(1, 2), 1: sample(1, 3), 2: sample(1, 4)})
    torque = SimArray([[0, 0, x] for x in [1.0, 2.0, 4.0]], L + " Myr^-1")
    gravity = SimArray([[0, 0, x] for x in [0.75, 0.25]], L)
    result = angular_momentum_budget(
        tracks,
        times=SimArray([0, 1000, 3000], "kyr"),
        ids=[1],
        torques={"gravity": torque},
        impulses={"gravity": gravity},
    )
    np.testing.assert_allclose(result.quadrature["gravity"][:, 2], [1.5, 6])
    np.testing.assert_allclose(result.terms["gravity"], gravity)
    np.testing.assert_allclose(result.residual[:, 2], [0.25, 0.75])


def test_accelerating_origin_and_rotation_are_explicit():
    tracks = particle_trajectories({0: sample(1, 2), 1: sample(1, 2)})
    rotation = np.array([np.eye(3), [[1, 0, 0], [0, 0, 1], [0, -1, 0]]])
    times = SimArray([0.0, 1.0], "kpc s km^-1")
    result = angular_momentum_budget(
        tracks,
        times=times,
        ids=[1],
        frame_velocity=[[0, 0, 0], [0, 1, 0]],
        center=[[0, 0, 0], [0, 0.5, 0]],
        basis=rotation,
    )
    np.testing.assert_allclose(result.delta, [[0, 1, -2]])
    np.testing.assert_allclose(result.terms["translation"], [[0, -1, 0]])
    np.testing.assert_allclose(result.terms["rotation"], [[0, 2, -2]])
    np.testing.assert_allclose(result.residual, 0, atol=1e-14)


def test_eulerian_surface_replaces_membership_and_mass_changes():
    tracks = particle_trajectories({0: sample(1, 2), 1: sample(2, 2, ids=(1, 2))})
    outward = {"angular_momentum": {"net": SimArray([0, 0, -5.0], L + " Myr^-1"), "coverage": 0.75}}
    data = angular_momentum_budget(tracks, times=[0, 1], mode="eulerian", fluxes={0: outward, 1: outward})
    np.testing.assert_allclose(data.delta, [[0, 0, 6]])
    np.testing.assert_allclose(data.mass_change, [[0, 0, 2]])
    np.testing.assert_allclose(data.membership, [[0, 0, 4]])
    np.testing.assert_allclose(data.terms["boundary"], [[0, 0, 5]])
    np.testing.assert_allclose(data.residual, [[0, 0, 1]])
    assert data.surface_coverage["angular_momentum"].tolist() == [0.75, 0.75]
    assert not data.surface_verified.any()


def test_half_turn_preserves_the_size_of_unassigned_momentum_and_recorded_impulse():
    frames = [sample(1, 1), sample(1, 4)]
    kick = SimArray([[0.0, 0, 1.0]], L)
    end = np.diag([1.0, -1.0, -1.0])
    result = angular_momentum_budget(frames, [0, 1], ids=[1], basis=[np.eye(3), end], impulses={"gravity": kick})
    np.testing.assert_allclose(result.terms["gravity"], [[0, 0, -1]])
    np.testing.assert_allclose(result.terms["rotation"], [[0, 0, -2]])
    np.testing.assert_allclose(result.residual, [[0, 0, -2]])
    np.testing.assert_allclose(result.impulses["gravity"], result.terms["gravity"])


def test_corotating_velocity_changes_the_stock_and_rotation_once():
    frames = [sample(2, 4, x=2), sample(2, 4, x=2)]
    spin = SimArray([[0, 0, 0], [0, 0, 2]], "km s^-1 kpc^-1")
    data = angular_momentum_budget(frames, [0, 5], ids=[1], omega=spin)
    np.testing.assert_allclose(data.angular_momentum, [[0, 0, 16], [0, 0, 0]])
    np.testing.assert_allclose(data.terms["rotation"], [[0, 0, -16]])
    np.testing.assert_allclose(data.residual, 0)


def test_integrated_transport_uses_full_volume_with_no_discrete_exchange():
    frames = [sample(1, 2), sample(2, 2, ids=(1, 2))]
    kick = SimArray([[0, 0, 6.0]], L)
    result = angular_momentum_budget(frames, [0, 1], mode="eulerian", impulses={"boundary": kick})
    assert result.boundary_method == "impulse"
    np.testing.assert_array_equal(result.terms["boundary"], kick)
    assert "mass" not in result.terms
    np.testing.assert_array_equal(result.membership, [[0, 0, 4]])
    np.testing.assert_array_equal(result.residual, 0)
    with pytest.raises(ValueError, match="eulerian"):
        angular_momentum_budget(frames, [0, 1], ids=[1], impulses={"boundary": kick})


def test_temporal_alias_and_second_order_trapezoids_are_observable():
    def measure(t, values, derivatives):
        frames = [sample(1, value) for value in values]
        rates = SimArray(np.column_stack((np.zeros((len(t), 2)), derivatives)), L + " Myr^-1")
        return angular_momentum_budget(frames, t, ids=[1], torques={"gravity": rates})

    def error(n):
        t = np.linspace(0, 1, n + 1)
        result = measure(t, t**3, 3 * t**2)
        return -float(result.residual[:, 2].sum())

    assert error(4) == pytest.approx(4 * error(8))
    # A whole oscillation with equal endpoints can give a spurious secular torque.
    aliased = measure([0, 1], [0, 0], [2 * np.pi, 2 * np.pi])
    np.testing.assert_allclose(aliased.residual[:, 2], [-2 * np.pi])


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"mode": "spatial"}, "mode"),
        ({"mode": "eulerian", "ids": [1]}, "lagrangian"),
        ({"ids": []}, "cohort"),
        ({"ids": [1, 1]}, "unique"),
        ({"fluxes": {}}, "eulerian"),
        ({"basis": np.diag([-1, 1, 1])}, "orthonormal"),
        ({"basis": 2 * np.eye(3)}, "orthonormal"),
        ({"frame_velocity": (0, np.nan, 0)}, "finite"),
        ({"omega": (0, 1)}, "omega"),
        ({"torques": {"pressure": [[1, 0, 0], [2, 0, 0]]}}, "units"),
        ({"impulses": {"kick": SimArray(np.zeros((2, 3)), L)}}, "1 xyz"),
        ({"torques": {"translation": SimArray(np.zeros((2, 3)), TORQUE)}}, "translation"),
        ({"torques": {"mass": SimArray(np.zeros((2, 3)), TORQUE)}}, "mass"),
    ],
)
def test_reject_inconsistent_budget_inputs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        angular_momentum_budget([sample(1, 1), sample(1, 2)], [0, 1], **kwargs)


@pytest.mark.parametrize("times", [[0, 0], [1, 0], [0, np.inf], {0: 1}, [0]])
def test_require_one_increasing_time_per_output(times):
    with pytest.raises(ValueError, match="increasing|finite|times"):
        angular_momentum_budget([sample(1, 1), sample(1, 2)], times)


def test_surface_gap_and_unavailable_traction_have_independent_coverage():
    frames = [sample(1, i) for i in range(4)]
    zero = {"net": SimArray([0.0, 0, 0], TORQUE), "coverage": 1.0}
    flux = {"angular_momentum": zero, "pressure_torque": zero}
    partial = {"angular_momentum": zero}
    data = angular_momentum_budget(
        frames, [0, 1, 2, 3], mode="eulerian", fluxes={0: flux, 1: flux, 2: partial, 3: None}
    )
    assert data.surface_reasons == (None, None, None, "missing")
    assert data.valid.tolist() == [True, False, False]
    assert np.isnan(data.surface_coverage["pressure_torque"][2:]).all()
    assert np.isfinite(data.quadrature["boundary"][1]).all()
    assert np.isnan(data.residual[1:]).all()


def test_closed_inward_mesh_cannot_silently_reverse_a_control_volume():
    net = {"net": SimArray([1.0, 0, 0], TORQUE), "coverage": 1.0}
    flux = {"angular_momentum": net, "closed": True, "outward": False}
    with pytest.raises(ValueError, match="outward"):
        angular_momentum_budget([sample(1, 1)] * 2, [0, 1], mode="eulerian", fluxes={0: flux, 1: flux})


def test_track_levers_wrap_around_a_continuous_center_path():
    data = angular_momentum_budget(
        [sample(1, 2, x=0.1), sample(1, 2, x=0.3)],
        SimArray([0.0, 1.0], "kpc s km^-1"),
        ids=[1],
        center=[[9.9, 0, 0], [10.1, 0, 0]],
        box_size="10 kpc",
        frame_velocity=[0.2, 0, 0],
    )
    np.testing.assert_allclose(data.angular_momentum, [[0, 0, 0.4], [0, 0, 0.4]])
    np.testing.assert_allclose(data.residual, 0, atol=1e-14)
    np.testing.assert_array_equal(data.image_jumps, [0])
    assert data.valid.all() and not data.center_jumps.any()
    bad = angular_momentum_budget([sample(1, 2, x=4.9), sample(1, 2, x=5.1)], [0, 1], ids=[1], box_size=[10, 10])
    assert bad.image_jumps.tolist() == [1] and not bad.valid[0]
    assert np.isnan(bad.residual).all()
    seam = angular_momentum_budget(
        [sample(1, 2, x=0.1), sample(1, 2, x=0.3)], [0, 1], ids=[1], center=[[9.9, 0, 0], [0.1, 0, 0]], box_size=10
    )
    assert seam.center_jumps.tolist() == [True] and not seam.valid[0]
    with pytest.raises(ValueError, match="box_size"):
        angular_momentum_budget([sample(1, 1)] * 2, [0, 1], ids=[1], box_size=[10, -2])


def test_absent_surface_timeline_preserves_observed_changes_and_never_fills_with_membership():
    frames = {4: sample(1, 2), 8: sample(1, 3, ids=(2,))}
    inputs = dict(mode="eulerian", fluxes={4: None, 8: None})
    budget = angular_momentum_budget(frames, [0, 1], **inputs)
    assert budget.surface_reasons == ("missing", "missing")
    assert budget.boundary_method == "surface"
    assert np.isnan(budget.quadrature["boundary"]).all()
    np.testing.assert_allclose(budget.delta, [[0, 0, 1]])
    np.testing.assert_allclose(budget.membership, budget.delta)
    assert not budget.valid.any() and np.isnan(budget.residual).all()
    measured = angular_momentum_budget(frames, [0, 1], impulses={"boundary": SimArray([[0, 0, 1]], L)}, **inputs)
    assert measured.valid.all()
    np.testing.assert_allclose(measured.residual, 0)


def test_surface_sequence_uses_snapshot_order_and_the_same_unwrapped_periodic_origin():
    frames = {8: sample(1, 2, x=0.3), 4: sample(1, 2, x=0.1)}
    mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])

    def flux(center):
        return angular_momentum_flux(
            mesh, SimArray([0.0, 0, 1], "km s^-1"), SimArray(2.0, "Msol kpc^-3"), center=[center, 0, 0]
        )

    config = dict(mode="eulerian", center=[[-0.1, 0, 0], [0.1, 0, 0]], box_size=["10 kpc", "10000 pc"])
    data = angular_momentum_budget(frames, [0, 1], fluxes=[flux(-0.1), flux(0.1)], **config)
    assert data.valid.all()
    assert data.snapshots == (4, 8)
    assert data.surface_reasons == (None, None)
    np.testing.assert_allclose(data.box_size, [10, 10])
    config["center"] = [[9.9, 0, 0], [10.1, 0, 0]]
    shifted = angular_momentum_budget(frames, [0, 1], fluxes=[flux(-0.1), flux(0.1)], **config)
    np.testing.assert_allclose(shifted.residual, data.residual, atol=1e-13)
    with pytest.raises(ValueError, match="center"):
        angular_momentum_budget(frames, [0, 1], fluxes=[flux(-0.2), flux(0.1)], **config)
    with pytest.raises(ValueError, match="per epoch"):
        angular_momentum_budget(frames, [0, 1], fluxes=[flux(-0.1)], **config)


def test_gaps_are_not_crossed_in_cumulative_time_accounts():
    frames = [sample(1, 1), sample(1, 2), None, sample(1, 3), sample(1, 5)]
    result = angular_momentum_budget(frames, [0, 2, 3, 4, 7], ids=[1])
    cumulative = result.cumulative()
    assert cumulative.valid.tolist() == [True, False, False, False]
    np.testing.assert_allclose(cumulative.residual[0], [0, 0, 1])
    assert np.isnan(cumulative.delta[1:]).all()
    tail = result.cumulative(start=3)
    np.testing.assert_array_equal(tail.time.in_units("Myr"), [7])
    np.testing.assert_allclose(tail.delta, [[0, 0, 2]])
    assert tail.valid.tolist() == [True]
    for bad in (-1, True, 4):
        with pytest.raises(ValueError):
            result.cumulative(start=bad)


def kick_log(**changes):
    # Deliberately unordered, with an unrelated ID and an update at the shared time.
    log = {
        "time": SimArray([1500.0, 250.0, 1000.0, 500.0], "kyr"),
        "mass": SimArray([1.0, 1.0, 2.0, 1.0], "Msol"),
        "lever": SimArray(np.array([[2.0, 0, 0], [1.0, 0, 0], [1.0, 0, 0], [1.0, 0, 0]]) * 1000, "pc"),
        "delta_velocity": SimArray([[0, 1.0, 0], [0, 1.0, 0], [0, 1.0, 0], [0, 99.0, 0]], "km s^-1"),
        "ids": [1, 1, 1, 2],
    }
    return {**log, **changes}


def test_logged_kicks_use_event_masses_and_left_open_time_intervals():
    frames = [sample(1, 1), sample(1, 4), sample(1, 6)]
    rates = SimArray(np.zeros((3, 3)), TORQUE)
    result = angular_momentum_budget(
        frames, [0, 1, 2], ids=[1], torques={"gravity": rates}, impulses={"gravity": kick_log(complete=True)}
    )
    np.testing.assert_allclose(result.impulses["gravity"].in_units(L), [[0, 0, 3], [0, 0, 2]])
    np.testing.assert_allclose(result.residual, 0)
    np.testing.assert_allclose(result.quadrature["gravity"], 0)
    assert result.kick_coverage["gravity"]["events"].tolist() == [3, 1]
    assert result.kick_coverage["gravity"]["used"].tolist() == [2, 1]
    assert result.kick_coverage["gravity"]["complete"].tolist() == [True, True]


@pytest.mark.parametrize("unit, same_clock", [("Myr", True), ("Gyr", False), ("Gyr", True)])
@pytest.mark.parametrize("step", [9.0, 51.0])
def test_kick_clock_preserves_converted_endpoints_and_the_next_representable_event(unit, same_clock, step):
    epochs = SimArray([0.0, step, 2 * step], "Myr")
    if same_clock:
        epochs = epochs.in_units(unit)
    frames = [sample(1, 1), sample(1, 3), sample(1, 6)]
    event = epochs[[2, 1, 1, 1]].in_units(unit)
    # The second event is genuinely later than the first interval's end.
    event[1] = np.nextafter(float(event[1]), np.inf)
    result = angular_momentum_budget(frames, epochs, ids=[1], impulses={"gravity": kick_log(time=event, complete=True)})
    assert result.kick_coverage["gravity"]["events"].tolist() == [2, 2]
    assert result.kick_coverage["gravity"]["used"].tolist() == [1, 2]
    np.testing.assert_allclose(result.residual, 0.0)
    event[0] = np.nextafter(float(event[0]), np.inf)
    with pytest.raises(ValueError, match="kick time"):
        angular_momentum_budget(frames, epochs, ids=[1], impulses={"gravity": kick_log(time=event)})


def test_kick_clock_resolves_exact_integer_submultiples():
    frames = [sample(1, 1), sample(1, 3), sample(1, 6)]
    events = SimArray([2000.0, np.nextafter(1000.0, np.inf), 1000.0, 500.0], "kyr")
    result = angular_momentum_budget(
        frames, [0, 1, 2], ids=[1], impulses={"gravity": kick_log(time=events, complete=True)}
    )
    assert result.kick_coverage["gravity"]["events"].tolist() == [2, 2]
    np.testing.assert_allclose(result.residual, 0.0)


def test_recorded_kicks_distinguish_unobserved_intervals_from_reported_zero():
    frames = [sample(1, i) for i in range(4)]

    def budget(log):
        return angular_momentum_budget(frames, [0, 1, 2, 3], ids=[1], impulses={"feedback": log})

    unknown = budget(kick_log())
    assert unknown.valid.tolist() == [True, True, False]
    assert unknown.kick_coverage["feedback"]["complete"] is None
    flagged = budget(kick_log(complete=[True, False, True]))
    assert flagged.valid.tolist() == [True, False, True]
    np.testing.assert_allclose(flagged.impulses["feedback"][-1], 0)
    assert np.isnan(flagged.residual[1]).all()
    np.testing.assert_allclose(flagged.residual[2], [0, 0, 1])


def test_eulerian_kicks_follow_persistent_ids_or_instantaneous_volume():
    frames = [sample(1, 1), sample(1, 4, ids=(1, 2)), sample(1, 6)]
    members = angular_momentum_budget(frames, [0, 1, 2], mode="eulerian", impulses={"gravity": kick_log()})
    np.testing.assert_allclose(members.impulses["gravity"][:, 2], [3, 2])
    np.testing.assert_allclose(members.residual, 0)
    inside = kick_log(inside=[False, True, False, True])
    del inside["ids"]
    volume = angular_momentum_budget(
        frames, [0, 1, 2], mode="eulerian", impulses={"gravity": inside, "boundary": SimArray(np.zeros((2, 3)), L)}
    )
    np.testing.assert_allclose(volume.impulses["gravity"][:, 2], [100, 0])
    assert volume.kick_coverage["gravity"]["used"].tolist() == [2, 0]


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"ids": [1, 1, 1]}, "ids"),
        ({"time": SimArray([0.0, 0.25, 1.0, 1.2], "Myr")}, "time"),
        ({"time": SimArray([0.01, 0.25, 1.0, 2.5], "Myr")}, "time"),
        ({"time": [0.5, 1, 1.5, 2.0]}, "units"),
        ({"mass": SimArray([-1, 1, 1, 1], "Msol")}, "mass"),
        ({"delta_velocity": SimArray(np.ones((4, 2)), "km s^-1")}, "delta_velocity"),
        ({"complete": [True]}, "complete"),
        ({"complete": [1, 1]}, "complete"),
        ({"other": 1}, "fields"),
    ],
)
def test_invalid_kick_columns_fail_before_accumulation(change, reason):
    with pytest.raises(ValueError, match=reason):
        angular_momentum_budget([sample(1, 0)] * 3, [0, 1, 2], ids=[1], impulses={"wind": kick_log(**change)})


@pytest.mark.parametrize("mode", ["lagrangian", "eulerian"])
def test_free_streaming_with_mass_exchange_closes_in_a_moving_rotating_frame(mode):
    # Constant inertial velocities allow an independent endpoint stock at arbitrary times.
    times = np.array([0.0, 0.2, 0.45, 1.0])
    x = np.array([[0, 2, 3], [1, 3, -2], [4, 0, 2]])
    v = np.array([[1, 2, 0], [-3, 1, 1], [2, 1, 0]])
    center = np.column_stack((times**2, -times, times))
    bulk = np.column_stack((2 * times, -np.ones_like(times), np.ones_like(times)))
    angle = 1.5 * np.pi * times
    spin = [0, 0, 1.5 * np.pi]
    axes = []
    frames = []
    expected = []
    select = ParticleSample([1, 2, 3], fields={"mass": "Msol"})
    for i, t in enumerate(times):
        rows = np.roll(np.arange(3), i)[: 2 if mode == "eulerian" else 3]
        pos, mass = x[rows] + t * v[rows], 1.0 + (1 + rows) * t
        sim = pynbody.new(gas=len(rows))
        sim["pos"] = SimArray(pos, "kpc")
        sim["vel"] = SimArray(v[rows].astype(float), "km s^-1")
        sim["mass"] = SimArray(mass, "Msol")
        sim["iord"] = rows + 1
        frames.append(select(sim))
        c, s = np.cos(angle[i]), np.sin(angle[i])
        rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        axes.append(rotation)
        lever = pos - center[i]
        local_vel = v[rows] - bulk[i] - np.cross(spin, lever)
        expected.append(mass @ np.cross(lever @ rotation.T, local_vel @ rotation.T))
    b = angular_momentum_budget(
        frames, SimArray(times, "kpc s km^-1"), mode=mode, center=center, frame_velocity=bulk, basis=axes, omega=spin
    )
    assert b.valid.all()
    np.testing.assert_allclose(b.angular_momentum, expected, atol=2e-13)
    np.testing.assert_allclose(b.residual, 0, atol=2e-13)
    np.testing.assert_allclose(b.cumulative().predicted[-1], expected[-1] - expected[0], atol=2e-13)
