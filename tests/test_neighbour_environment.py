"""Periodic halo neighbourhoods tested against direct minimum-image distances."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.properties import neighbour_environment


def test_wrap_self_coincident_distinct_id_equal_mass_and_units():
    pos = SimArray([[0, 0, 0], [-1, 0, 0], [0, 0, 0], [1, 0, 0], [5, 0, 0]], "kpc")
    ids = [2**63 + i for i in range(len(pos))]
    mass = SimArray([1.0, 3.0, 1.0, 5.0, 10.0], "Msol")
    result = neighbour_environment(
        pos,
        mass,
        boxsize="10000 pc",
        radius="1000 pc",
        targets=[0, 4],
        neighbours=[3, 2, 1, 0],
        orders=(1, 2, 4, 5),
        ids=ids,
    )
    assert result.targets == (ids[0], ids[4])
    np.testing.assert_equal(result.available, [3, 4])
    np.testing.assert_equal(result.count, [3, 0])
    np.testing.assert_allclose(result.distances[1].in_units("pc"), [0, 4000])
    np.testing.assert_allclose(result.distances[2], [1, 4])
    np.testing.assert_allclose(result.distances[4], [np.nan, 5])
    assert np.isnan(result.distances[5]).all()
    assert result.nearest_more_massive == (ids[1], None)
    np.testing.assert_allclose(result.nearest_distance, [1, np.nan])
    np.testing.assert_allclose(result.max_mass_ratio, [5, np.nan])
    np.testing.assert_equal(result.isolated, [False, True])
    assert pos[1, 0] == -1


def test_threshold_and_empty_reference():
    kwargs = {"positions": [[1.0, 1, 1], [1.0, 1, 2]], "masses": [10, 1], "radius": 2, "boxsize": 10, "orders": (1,)}
    np.testing.assert_equal(neighbour_environment(**kwargs, isolation_ratio=0.1).isolated, [False, False])
    np.testing.assert_equal(neighbour_environment(**kwargs, isolation_ratio=0.11).isolated, [True, False])
    empty = neighbour_environment(**kwargs, neighbours=[])
    np.testing.assert_equal(empty.count, [0, 0])
    assert np.isnan(empty.distances[1]).all()
    assert empty.nearest_more_massive == (None, None)
    assert neighbour_environment(**kwargs, targets=[]).targets == ()


def test_cosmological_distances_use_snapshot_context():
    sim = pynbody.new(dm=2)
    sim.properties.update(a=0.25, h=0.5)
    sim["pos"].units = "kpc a h^-1"
    sim["x"][:] = [1, 9]
    env = neighbour_environment(sim["pos"], [2, 1], boxsize="5 kpc", radius="1000 pc", orders=[1])
    np.testing.assert_equal(env.count, [1, 1])
    np.testing.assert_allclose(env.distances[1].in_units("kpc"), [1.0, 1.0])
    assert env.nearest_distance.in_units("pc")[1] == pytest.approx(1000)


@pytest.mark.parametrize("factor", [1e-190, 1e190])
def test_distances_stay_finite_and_accurate_under_unit_rescaling(factor):
    pos = np.array([[0.0, 0, 0], [3.0, 4, 0], [6, 0, 0]]) * factor
    result = neighbour_environment(pos, [1, 2, 3], radius=5.5 * factor, boxsize=20 * factor, orders=[1], targets=[0])
    np.testing.assert_allclose(result.distances[1] / factor, [5], rtol=1e-14)
    np.testing.assert_allclose(result.nearest_distance / factor, [5], rtol=1e-14)
    np.testing.assert_equal(result.count, [1])


def test_search_beyond_nearest_k_for_massive_neighbour():
    pos = np.zeros((40, 3))
    pos[:, 0] = np.arange(40)
    result = neighbour_environment(pos, np.r_[2.0, np.ones(38), 3.0], boxsize=100, radius=4, orders=(3,), targets=[0])
    assert result.nearest_more_massive == (39,)
    np.testing.assert_allclose(result.nearest_distance, [39])


def test_projected_periodic_cylinder_includes_both_boundaries_and_retains_ids():
    sim = pynbody.new(dm=6)
    sim.properties.update(a=0.25, h=0.5)
    sim["pos"].units = "kpc a h^-1"
    sim["pos"][:] = [[0, 0, 0], [9, 0, 8], [1, 0, 2], [0, 0, -1], [0, 0, 3], [3, 4, 0]]
    ids = [2**63 + i for i in range(len(sim))]
    result = neighbour_environment(
        sim["pos"],
        [3, 4, 6, 1, 50, 100],
        boxsize="5 kpc",
        radius="500 pc",
        sightline_axis=2,
        half_depth="1000 pc",
        targets=[0],
        neighbours=[5, 4, 3, 2, 1, 0],
        orders=(1, 2, 4, 5),
        ids=ids,
    )
    assert result.targets == (ids[0],)
    assert result.available[0] == 4 and result.count[0] == 3
    assert result.max_mass_ratio[0] == 2
    assert result.nearest_more_massive == (ids[1],)
    assert result.nearest_distance.in_units("pc")[0] == pytest.approx(500)
    assert result.distances[1][0] == 0
    assert result.distances[2].in_units("kpc")[0] == pytest.approx(0.5)
    assert result.distances[4].in_units("kpc")[0] == pytest.approx(2.5)
    assert np.isnan(result.distances[5][0])


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("depth", [0.03, 1.7, 5, 6])
def test_projected_neighbours_against_periodic_brute_force(axis, depth):
    rng = np.random.default_rng(42)
    pos = rng.uniform(-10, 20, (300, 3))
    mass = rng.uniform(1, 20, len(pos))
    targets = np.arange(0, len(pos), 7)
    ref = np.arange(0, len(pos), 2)
    result = neighbour_environment(
        pos,
        mass,
        boxsize=10,
        radius=2,
        targets=targets,
        neighbours=ref[::-1],
        sightline_axis=axis,
        half_depth=depth,
        orders=(1, 5, 15),
        isolation_ratio=0.7,
    )
    assert set(result.distances) == {1, 5, 15}
    for i, t in enumerate(targets):
        dx = pos[ref] - pos[t]
        wrapped = dx - np.rint(dx / 10) * 10
        valid = (np.abs(wrapped[:, axis]) <= depth) & (ref != t)
        selected = ref[valid]
        d = np.linalg.norm(np.delete(wrapped[valid], axis, axis=1), axis=1)
        assert result.available[i] == len(selected)
        assert result.count[i] == np.count_nonzero(d <= 2)
        ratios = mass[selected[d <= 2]] / mass[t]
        assert result.isolated[i] == (not np.any(ratios >= 0.7))
        expected_ratio = ratios.max() if ratios.size else np.nan
        np.testing.assert_allclose(result.max_mass_ratio[i], expected_ratio, rtol=1e-13)
        for k, distances in result.distances.items():
            expected = np.sort(d)[k - 1] if len(d) >= k else np.nan
            np.testing.assert_allclose(distances[i], expected, rtol=1e-12)
        larger = np.flatnonzero(mass[selected] > mass[t])
        if larger.size:
            j = larger[np.argmin(d[larger])]
            assert result.nearest_more_massive[i] == selected[j]
            assert result.nearest_distance[i] == pytest.approx(d[j], rel=1e-12)
        else:
            assert result.nearest_more_massive[i] is None and np.isnan(result.nearest_distance[i])


def test_gadget_mixed_membership_brute_force_and_reordered_neighbours(subfind):
    cat = subfind.halos().get_properties_all_halos()
    pos = cat["CenterOfMass"]
    mass = cat["Mass"]
    L = subfind.properties["boxsize"].in_units(pos.units, **subfind.conversion_context())
    targets = np.arange(0, len(pos), 31)
    ref = np.arange(0, len(pos), 2)
    opts = {"boxsize": L, "radius": 0.07 * L, "targets": targets}
    result = neighbour_environment(pos, mass, neighbours=ref, **opts)
    reversed_ref = neighbour_environment(pos, mass, neighbours=ref[::-1], **opts)
    np.testing.assert_equal(result.count, reversed_ref.count)
    np.testing.assert_allclose(result.distances[5], reversed_ref.distances[5], rtol=1e-12)
    assert result.nearest_more_massive == reversed_ref.nearest_more_massive
    for i, t in enumerate(targets):
        selected = ref[ref != t]
        dx = np.asarray(pos)[selected] - np.asarray(pos)[t]
        d = np.linalg.norm(dx - np.rint(dx / L) * L, axis=1)
        for k in (3, 5, 10):
            assert result.distances[k][i] == pytest.approx(np.sort(d)[k - 1], rel=1e-12)
        inside = d <= 0.07 * L
        assert result.count[i] == inside.sum()
        ratio = np.asarray(mass)[selected] / np.asarray(mass)[t]
        assert result.isolated[i] == (not np.any(inside & (ratio >= 0.1)))
        if inside.any():
            assert result.max_mass_ratio[i] == pytest.approx(ratio[inside].max(), rel=1e-12)
        bigger = np.flatnonzero(ratio > 1)
        if bigger.size:
            j = bigger[np.argmin(d[bigger])]
            assert result.nearest_more_massive[i] == selected[j]
            assert result.nearest_distance[i] == pytest.approx(d[j], rel=1e-12)
        else:
            assert result.nearest_more_massive[i] is None


@pytest.mark.parametrize(
    "args",
    [
        {"boxsize": 0},
        {"radius": -1},
        {"orders": (1, 1)},
        {"orders": (True,)},
        {"orders": ()},
        {"targets": [2]},
        {"neighbours": [0, 0]},
        {"positions": np.ones((2, 2))},
        {"positions": SimArray(np.ones((2, 3)), "Msol")},
        {"masses": SimArray([1, 1], "kpc")},
        {"positions": np.ones((2, 3)) * np.nan},
        {"masses": [1, 0]},
        {"masses": np.ma.array([1, 1], mask=[0, 1])},
        {"radius": "1 kpc"},
        {"ids": [None, None]},
        {"isolation_ratio": np.inf},
        {"sightline_axis": 1},
        {"half_depth": 1},
        {"sightline_axis": -1, "half_depth": 1},
        {"sightline_axis": True, "half_depth": 1},
        {"sightline_axis": 3, "half_depth": 1},
        {"sightline_axis": 1, "half_depth": 0},
        {"sightline_axis": 2, "half_depth": "1 kpc"},
    ],
)
def test_bad_environment_input(args):
    kwargs = {"positions": np.zeros((2, 3)), "masses": [1, 1], "boxsize": 3, "radius": 1}
    with pytest.raises(ValueError):
        neighbour_environment(**(kwargs | args))
