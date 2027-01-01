"""Compilation and output cadence preserve the admissibility of a measured orbit."""

import numpy as np
import pytest
from test_adaptive_potential import scf, sphere, truth
from test_potential_quality import ring

from pynbodyext import properties as p
from pynbodyext.calculate import ValueCodec
from pynbodyext.kernels.orbit_units import KPC_PER_MYR


def fitted(tolerance):
    sample = {"inner": ring(0.84, -0.02), "outer": ring(1.16, 0.02)}
    return p.fit_adaptive_potential(
        *sphere(192), targets=sample, goal="smooth", reference=truth, candidates=scf(0, 0), limits={"force": tolerance}
    )


@pytest.mark.parametrize("backend", ["auto", "numpy"])
def test_compiled_field_keeps_a_central_collision_and_a_smooth_control(backend):
    for radius in (0.0, 1.0):
        model = p.isochrone_potential(1e11, radius)
        original = p.orbital_actions(model, [8, 0, 0], [20, 0, 0], method="spherical")
        field = model.compile(backend=backend)
        result = p.orbital_actions(field, [8, 0, 0], [20, 0, 0], method="spherical")
        if radius:
            assert result.valid[0] and original.valid[0]
            np.testing.assert_allclose(result.jr, original.jr)
        else:
            assert not result.valid[0] and result.reasons[result.reason[0]] == "singular_chart"


@pytest.mark.parametrize("backend", ["auto", "numpy"])
def test_compiled_fit_decision_survives_source_edits_and_portable_replay(backend):
    model = fitted(1e-11)
    assert not model.quality["passed"]
    pos = np.array([[1.0, 0, 0], [1.4, 0, 0]])
    vel = np.zeros_like(pos)
    vel[:, 1] = np.sqrt(-pos[:, 0] * np.asarray(model.acceleration(pos))[:, 0])
    expected = model.integrate(pos, vel, dt=0.5, steps=1024)
    field = model.compile(backend=backend)
    model.components[0]["coefficients"][...] = 0
    model.quality["passed"] = True
    track = p.integrate_orbit(field, pos, vel, dt=0.5, steps=1024)
    codec = ValueCodec(portable_only=True)
    replay = codec.decode(codec.encode(track))
    np.testing.assert_allclose(replay.position, expected.position, atol=2e-10)
    assert replay.potential_quality == expected.potential_quality
    assert replay.in_sample_bounds.tolist() == [True, False]
    assert p.build_library(replay, classify=True, max_samples=12).family.tolist() == ["unclassified"] * 2


def test_compiled_oblate_field_rejects_a_spherical_interpretation():
    model = p.isochrone_potential(1e11, 4, vertical_scale=1)
    for source in (model, model.compile()):
        with pytest.raises(ValueError, match="spherical field"):
            p.orbital_actions(source, [3, 0, 0], [0, 100, 0], method="spherical")


def test_adaptive_endpoints_detect_an_excursion_between_saved_periods():
    model = fitted(0.05)
    speed = np.sqrt(-float(model.acceleration([1, 0, 0])[0]))
    period = 2 * np.pi / (KPC_PER_MYR * speed)
    height = np.array([0.01, 0.025])
    q = np.tile([1.0, 0.0, 0.0], (2, 1))
    v = speed * np.column_stack((np.zeros(2), np.sqrt(1 - height**2), height))
    track = model.integrate(q, v, dt=period / 8, steps=16, stride=8, method="dop853")
    assert np.max(np.abs(track.position[:, :, 2])) < 0.02
    assert len(track.accepted_dt) > len(track.time)
    assert track.in_sample_bounds.tolist() == [True, False]


def test_unsaved_excursion_disqualifies_an_orbit_without_changing_the_saved_track():
    model = fitted(0.05)
    assert model.quality["passed"]
    speed = np.sqrt(-float(model.acceleration([1, 0, 0])[0]))
    # A tilted circular orbit in the fitted spherical monopole has z_max = sin(i) kpc.
    height = np.array([0.019, 0.0201, 0.025])
    p0 = np.tile([1.0, 0.0, 0.0], (len(height), 1))
    v0 = speed * np.column_stack((np.zeros_like(height), np.sqrt(1 - height**2), height))
    params = {"dt": 2 * np.pi / (120 * KPC_PER_MYR * speed), "steps": 1200, "method": "yoshida4"}
    dense = model.integrate(p0, v0, **params)
    sparse = model.integrate(p0, v0, stride=12, **params)
    np.testing.assert_array_equal(sparse.position, dense.position[::12])
    assert np.max(np.abs(sparse.position[:, 1, 2])) < 0.02 < np.max(np.abs(dense.position[:, 1, 2]))
    assert dense.in_sample_bounds.tolist() == sparse.in_sample_bounds.tolist() == [True, False, False]
    assert p.build_library(sparse, classify=True, max_samples=12).family[1] == "unclassified"


@pytest.mark.parametrize("method", ["leapfrog", "dop853"])
def test_initial_position_alone_is_outside_the_sample(method):
    model = fitted(0.05)
    track = model.integrate([1, 0, 0.021], [0, 0, -40], dt=0.1, steps=1, method=method)
    assert track.position[0, 0, 2] > 0.02 > track.position[1, 0, 2] > 0
    assert track.in_sample_bounds.tolist() == [False]
