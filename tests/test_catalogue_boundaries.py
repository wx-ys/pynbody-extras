"""Physical selection limits and reuse of measured neighbour geometry."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.properties import (
    NeighbourDensity,
    match_controls,
    neighbour_density,
    neighbour_environment,
    stack_profiles,
    star_forming_sequence,
)


@pytest.mark.parametrize(
    "left,right,unit,match",
    [
        (1.0, 1.1, "kpc", 1),
        (1000.0, 1100.0, "pc", 1),
        (1000.0, 1100.01, "pc", None),
        (1.0, 1.09999, "kpc", 1),
        (0.001956, 0.002056, "Mpc", 1),
        (0.001956, 0.00205601, "Mpc", None),
        (np.float32(1.0), np.float32(1.1), "kpc", 1),
        (1.0, np.nextafter(1.1, 2.0), "kpc", None),
    ],
)
def test_inclusive_caliper(left, right, unit, match):
    (row,) = match_controls(
        {"x": SimArray([left, right], unit)}, [0], [1], scales={"x": "1 kpc"}, calipers={"x": "100 pc"}
    )
    assert row.control == match


@pytest.mark.parametrize(
    "values,limit",
    [([1.0, np.nextafter(1.0, 2.0)], 0), ([2**61, 2**61 + 2], 1), ([0, 2**53 + 1], 2**53), ([1e16, 1e16 + 2], 0.1)],
)
def test_no_fuzzy_equality_for_resolved_controls(values, limit):
    (row,) = match_controls({"x": values}, [0], [1], scales={"x": 1}, calipers={"x": limit})
    assert row.control is None


def test_stack_uses_each_snapshot_for_physical_fields():
    early, late = pynbody.new(gas=1), pynbody.new(gas=1)
    early.properties.update(a=0.5, h=0.7)
    late.properties.update(a=1.0, h=0.5)
    a = SimArray([1.4], "a kpc h^-1", sim=early)
    b = SimArray([0.5], "a kpc h^-1", sim=late)
    for pair in ((a, b), (a.in_units("pc"), b), (b, a.in_units("pc")), (np.ma.array(a, mask=False), b)):
        result = stack_profiles([{"radial_edges": [0, 1], "q": q} for q in pair], "q", percentiles=[0, 50, 100])
        np.testing.assert_allclose(result.values.in_units("kpc"), 1.0)
        assert result.counts.item() == 2 and result.values.sim is None
    with pytest.raises(ValueError, match="units"):
        stack_profiles([{"radial_edges": [0, 1], "q": SimArray([1.0], "a kpc")}], "q")


def test_strict_dex_boundary_preserves_zero_and_unknown():
    result = star_forming_sequence(
        [1e10] * 6, [530.0, 53.0, 52.99, 53.01, 0, np.nan], [9, 11], reference=[True] + [False] * 5
    )
    assert result.offset_dex[1] == -1
    assert result.offset_dex[2] < -1 < result.offset_dex[3]
    assert np.isneginf(result.offset_dex[4]) and np.isnan(result.offset_dex[5])
    assert result.quenched_fraction[0] == 2 / 5


def test_masked_position_units_and_missingness_agree_for_both_paths():
    data = SimArray([[0.0, 0, 0], [1000.0, 0, 0]], "pc")
    wrapped = np.ma.array(data, mask=False)

    def ranks():
        return neighbour_environment(wrapped, [1, 2], boxsize="10 kpc", radius="1 kpc", orders=(1,))

    for sample in (wrapped, ranks()):
        result = neighbour_density(sample, 1)
        np.testing.assert_allclose(result["distance"], 1.0)
        np.testing.assert_allclose(result["number_density"], 3 / (4 * np.pi))
    wrapped.mask[1, 0] = True
    with pytest.raises(ValueError):
        ranks()
    with pytest.raises(ValueError):
        neighbour_density(wrapped, 1)


@pytest.mark.parametrize(
    "x,inside", [(0.2, True), (-0.2, True), (0.20001, False), (-0.20001, False), (-np.nextafter(0.2, 1.0), False)]
)
def test_inclusive_mirrored_sphere_and_slab(x, inside):
    pos = [[0.0, 0.0, 0.0], [x, 0.0, 0.0]]
    opts = {"positions": pos, "masses": [1, 2], "boxsize": 100, "radius": 0.2, "orders": (1,), "targets": [0]}
    sphere = neighbour_environment(**opts)
    slab = neighbour_environment(**opts, sightline_axis=0, half_depth=0.2)
    for env in (sphere, slab):
        assert env.count[0] == inside and env.isolated[0] != inside
        assert np.isfinite(env.max_mass_ratio[0]) == inside
    assert slab.available[0] == inside
    assert sphere.distances[1][0] == sphere.nearest_distance[0] == abs(x)
    assert neighbour_density(pos, 1, box_size=100)["distance"][0] == abs(x)


def test_rounded_candidates_keep_original_order_and_distinct_radii():
    pos = [[0, 0, 0], [-0.2, 0, 0], [0.2, 0, 0], [np.nextafter(0.2, 1.0), 0, 0]]
    env = neighbour_environment(
        pos, [1, 3, 2, 4], boxsize=100, radius=0.2, orders=(1,), targets=[0], neighbours=[3, 2, 1]
    )
    assert env.nearest_more_massive == (1,)
    assert env.count[0] == 2 and env.max_mass_ratio[0] == 3
    assert neighbour_density(pos, 3, box_size=100)["distance"][0] == np.nextafter(0.2, 1.0)


@pytest.mark.parametrize("depth", [1000, 50000])
def test_rank_reuse_carries_projection_and_depth(depth):
    pos = SimArray([[0, 0, 0], [1000, 0, 500]], "pc")
    opts = {"positions": pos, "masses": [1, 2], "boxsize": 100000, "radius": 2000, "orders": (1,)}
    env = neighbour_environment(**opts, sightline_axis=2, half_depth=depth)
    assert env.sightline_axis == 2 and env.half_depth == depth and str(env.length_unit) == "pc"
    for axis in (None, "z"):
        d = neighbour_density(env, 1, projection=axis)
        np.testing.assert_allclose(d["number_density"].in_units("kpc^-2"), 1 / np.pi)
    for sample in (env, neighbour_environment(**opts)):
        with pytest.raises(ValueError, match="projection"):
            neighbour_density(sample, 1, projection="x")


def test_live_neighbour_distance_uses_original_periodic_coordinates():
    sim = pynbody.new(dm=2)
    sim["pos"].units = "kpc"
    sim["pos"][1, 0] = -0.2
    recipe = NeighbourDensity(k=1, box_size=100)
    assert recipe(sim)["distance"][0] == 0.2
    assert recipe.signature_version == 1


def test_periodic_index_matches_full_distances_even_inside_a_rounding_interval():
    from pynbodyext.kernels.environment import PeriodicSearch

    points = np.array([[0.0], [-1e-16], [2e-16], [1.0], [1.0 + 2e-16]])
    search = PeriodicSearch(points, np.arange(len(points)), 100.0)
    d = np.abs(points - points.T)
    for k in range(1, len(points)):
        np.testing.assert_array_equal(search.self_rank(k), np.sort(d, axis=1)[:, k])
    np.testing.assert_array_equal(search.counts(np.arange(len(points)), 1e-16), (d <= 1e-16).sum(axis=1))
