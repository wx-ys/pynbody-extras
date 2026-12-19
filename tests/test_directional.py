"""Spherical-shell profiles in specified angular cells."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.directional import DirectionalCGM


def particles(pos, temp, mass=None):
    s = pynbody.new(gas=len(pos))
    s["pos"].units = "kpc"
    s["mass"].units = "Msol"
    s["pos"][:] = pos
    s["mass"][:] = 1 if mass is None else mass
    s["temp"] = SimArray(temp, "1000 K")
    return s


def test_spherical_jump_and_calculator_replay():
    rng = np.random.default_rng(200)
    directions = rng.normal(size=(91, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    weights = np.full(len(directions), 4 * np.pi / len(directions))
    sim = particles(
        np.vstack([r * directions for r in (0.5, 1.5, 2.5, 3.5)]), np.repeat([2.0, 2.0, 10.0, 10.0], len(directions))
    )
    calc = DirectionalCGM([0, 1, "2 kpc", 3, 4], directions, weights)
    directions[:] = weights[:] = 0
    replay = CalculatorBase.from_key(calc.signature_key)
    assert replay.signature_key == calc.signature_key
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(replay(sim)))
    np.testing.assert_array_equal(data["count"], np.ones((4, 91)))
    np.testing.assert_allclose(data["mean"][:, 0], [2e3, 2e3, 1e4, 1e4])
    np.testing.assert_allclose(data["candidate_radius"].in_units("pc"), 2000)
    np.testing.assert_allclose(data["coverage"], 1)
    np.testing.assert_allclose(data["vote_fraction"], [0, 1, 0])
    assert data["candidate_fraction"] == pytest.approx(1)


def test_weighted_thresholds_ignore_missing_shells_and_undefined_direction():
    sim = particles(
        [[0.4, 0, 0], [0.5, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0.5, 0], [0, 2, 0], [0, 0, 0], [3, 0, 0]],
        [1, 3, 5, 2, 1, 10, 1e9, 1e9],
        [1, 3, 1, 1, 1, 1, 1, 1],
    )
    d = DirectionalCGM([0, 1, 2, 3], [[1, 0, 0], [0, 1, 0]], [1, 3], threshold="5000 K")(sim)
    np.testing.assert_array_equal(d["count"], [[2, 1], [1, 0], [1, 1]])
    np.testing.assert_allclose(d["mass"], [[4, 1], [1, 0], [1, 1]])
    np.testing.assert_allclose(d["mean"], [[2500, 1000], [5000, np.nan], [2000, 10000]])
    np.testing.assert_allclose(d["coverage"], [1, 0.25, 1])
    np.testing.assert_allclose(d["candidate_radius"], [1, np.nan])
    np.testing.assert_allclose(d["vote_fraction"], [0.25, 0])
    assert d["candidate_fraction"] == 0.25


def test_jump_policy_rejects_small_changes_zero_mass_and_zero_denominator():
    sim = particles([[0.5, 0, 0], [1.5, 0, 0], [2.5, 0, 0], [3.5, 0, 0]], [1, 0, 1.1, 20], [1, 1, 1, 0])
    d = DirectionalCGM([0, 1, 2, 3, 4], [[1, 0, 0]], [1])(sim)
    assert d["candidate_fraction"] == 0
    np.testing.assert_allclose(d["coverage"], [1, 1, 1, 0])
    assert np.isnan(d["candidate_radius"]).all()


def test_single_unobserved_shell():
    sim = particles([[0, 0, 0]], [1])
    d = DirectionalCGM([0, 1], [[1, 0, 0]], [1])(sim)
    assert d["vote_fraction"].size == 0
    assert np.isnan(d["mean"]).all()
    assert d["candidate_fraction"] == 0


def test_nearest_direction_and_tied_radius_vote():
    sim = particles([[0.5, 0.5, 0], [1.5, 0, 0], [2.5, 0, 0]], [1, 3, 1])
    d = DirectionalCGM([0, 1, 2, 3], [[1, 0, 0], [0, 1, 0]], [2.0, 1.0])(sim)
    np.testing.assert_array_equal(d["count"], [[1, 0], [1, 0], [1, 0]])
    np.testing.assert_allclose(d["vote_fraction"], [2 / 3, 0])


@pytest.mark.parametrize(
    "directions,weights",
    [
        ([[0, 0, 0]], [1]),
        ([[1, 1, 0]], [1]),
        ([[1, 0, 0], [1, 0, 0]], [1, 1]),
        ([[1, 0, 0]], [0]),
        ([[1, 0, 0]], [np.nan]),
        ([[1, 0, 0]], [1, 2]),
    ],
)
def test_invalid_angular_grid(directions, weights):
    with pytest.raises(ValueError):
        DirectionalCGM([0, 1, 2], directions, weights)
