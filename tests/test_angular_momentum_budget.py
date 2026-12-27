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
