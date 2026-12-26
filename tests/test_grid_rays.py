"""Path ordering, finite slabs and formal emission and absorption solutions."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import (
    GridRay,
    OffAxisProjection,
    ParticleDeposit,
    grid_ray,
    off_axis_projection,
    ray_transfer,
)


@pytest.fixture
def grid():
    return {
        "axes": ("z", "x", "y"),
        "edges": ([0, 1], SimArray([0, 1000, 3000], "pc"), [0, 1]),
        "values": SimArray([[[1.0], [4.0]]], "K"),
        "weight": SimArray([[[4.0], [1.0]]], "Msol"),
    }


def test_ray_clipping_and_weighted_statistics(grid):
    starts = SimArray([-1000, 500, 500], "pc")
    end = [4, 0.5, 0.5]
    r = grid_ray(grid, starts, end, weight_field="weight")
    np.testing.assert_array_equal(r["indices"], [[0, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(r["length"].in_units("pc"), [1000, 2000])
    np.testing.assert_allclose(r["entry"][:, 0], [0, 1])
    np.testing.assert_allclose(r["exit"][:, 0], [1, 3])
    np.testing.assert_allclose(r["integral"].in_units("K pc"), 9000)
    assert r["mean"] == pytest.approx(2)
    assert r["variance"].in_units("K^2") == pytest.approx(2)
    assert r["maximum"] == 4
    assert r["peak_depth"] == pytest.approx(3)
    assert r["coverage"] == pytest.approx(0.6)
    rev = grid_ray(grid, end, starts)
    np.testing.assert_allclose(rev["entry"], r["exit"][::-1])
    np.testing.assert_allclose(rev["length"], r["length"][::-1])
    assert rev["peak_depth"] == pytest.approx(2)
    assert rev["mean"] == pytest.approx(3)


def test_corners_periodicity_and_boundaries():
    grid = {"axes": tuple("xyz"), "edges": ([0, 1, 2],) * 3, "values": np.ones((2, 2, 2))}
    r = grid_ray(grid, [-1] * 3, [3] * 3)
    np.testing.assert_array_equal(r["indices"], [[0] * 3, [1] * 3])
    np.testing.assert_allclose(r["length"], np.sqrt(3))
    grid["periodic"] = True
    r = grid_ray(grid, [-1] * 3, [5] * 3)
    np.testing.assert_array_equal(r["indices"], [[1] * 3, [0] * 3] * 3)
    np.testing.assert_allclose(r["entry"][:, 0], np.arange(-1, 5), atol=1e-14)
    assert r["coverage"] == pytest.approx(1)
    np.testing.assert_allclose(r["integral"].in_units("kpc"), 6 * np.sqrt(3))
    grid.update(periodic=False, include_rightmost=(False,) * 3)
    r = grid_ray(grid, [2, 0, 0], [2, 2, 2])
    assert r["indices"].shape == (0, 3) and r["coverage"] == 0
    assert np.isnan(r["mean"])
    r = grid_ray(grid, [1, 0, 0], [1, 2, 2])
    np.testing.assert_array_equal(r["indices"], [[1, 0, 0], [1, 1, 1]])


def test_random_segments_against_independent_cell_intersections():
    rng = np.random.default_rng(5432)
    edges = tuple(np.r_[0, np.sort(rng.uniform(0, 1, 4)), 1] for _ in range(3))
    grid = {"axes": tuple("xyz"), "edges": edges, "values": np.ones((5, 5, 5))}
    low = np.stack(np.meshgrid(*(e[:-1] for e in edges), indexing="ij"), axis=-1)
    high = np.stack(np.meshgrid(*(e[1:] for e in edges), indexing="ij"), axis=-1)
    for a, b in rng.uniform(-0.5, 1.5, (30, 2, 3)):
        r = grid_ray(grid, a, b)
        t0, t1 = (low - a) / (b - a), (high - a) / (b - a)
        left = np.maximum(0, np.max(np.minimum(t0, t1), axis=-1))
        right = np.minimum(1, np.min(np.maximum(t0, t1), axis=-1))
        length = np.maximum(right - left, 0) * np.linalg.norm(b - a)
        assert len(r["indices"]) == np.count_nonzero(length)
        np.testing.assert_allclose(length[tuple(r["indices"].T)], r["length"], atol=1e-13)


def test_off_axis_constant_slab_and_mask(grid):
    grid["values"][:] = 2
    view = off_axis_projection(grid, [1.5, 0.5, 0.5], [1, 1, 0], 0.5, 0.5, (2, 3), north=[0, 0, 1])
    assert view["mean"].shape == (2, 3)
    np.testing.assert_allclose(view["integral"], 1)
    np.testing.assert_allclose(view["coverage"], 1)
    grid["values"] = np.ma.array([[[1.0], [900.0]]], mask=[[[False], [True]]])
    grid["values"].units = units.K
    r = grid_ray(grid, [0, 0.5, 0.5], [3, 0.5, 0.5])
    np.testing.assert_array_equal(r["valid"], [True, False])
    assert r["coverage"] == pytest.approx(1 / 3)
    np.testing.assert_allclose(r["integral"].in_units("K kpc"), 1)
    assert r["mean"] == 1


def test_slab_transfer_in_order(grid):
    grid["j"] = SimArray([[[2.0], [2.0]]], "K kpc^-1")
    grid["alpha"] = SimArray([[[0.001], [0.001]]], "pc^-1")
    a, b = [0, 0.5, 0.5], [3, 0.5, 0.5]
    r = ray_transfer(grid, a, b, emissivity_field="j", opacity_field="alpha", incident=SimArray(3, "K"))
    assert r["intensity"].in_units("K") == pytest.approx(2 + np.exp(-3))
    assert r["optical_depth"] == pytest.approx(3)
    grid["alpha"][0, 0, 0] = 0
    grid["j"][0, 1, 0] = 0
    forward = ray_transfer(grid, a, b, emissivity_field="j", opacity_field="alpha")
    reverse = ray_transfer(grid, b, a, emissivity_field="j", opacity_field="alpha")
    assert forward["intensity"] == pytest.approx(2 * np.exp(-2))
    assert reverse["intensity"] == pytest.approx(2)
    grid["alpha"][0, 0, 0] = np.nan
    assert np.isnan(ray_transfer(grid, a, b, emissivity_field="j", opacity_field="alpha")["intensity"])


def test_moments_and_coverage_are_separate(grid):
    grid["weight"][0, :, 0] = [np.nan, 0.0]
    out = grid_ray(grid, [0, 0.5, 0.5], [3, 0.5, 0.5], weight_field="weight")
    assert out["integral"] == pytest.approx(9)
    assert out["coverage"] == 1
    assert out["weight_integral"] == 0
    assert np.isnan(out["mean"]) and np.isnan(out["variance"])


def test_projection_orientation_and_finite_depth():
    x, y, z = np.indices((3, 2, 4))
    grid = {
        "axes": tuple("xyz"),
        "edges": (np.arange(4), np.arange(3), np.arange(5)),
        "values": SimArray(x + 10 * y + 100 * z, "K"),
    }
    out = off_axis_projection(grid, [1.5, 1, 2], [0, 0, 1], [3, 2], 1, (3, 2))
    np.testing.assert_allclose(out["mean"], x[:, :, 0] + 10 * y[:, :, 0] + 150)
    np.testing.assert_allclose(out["peak_depth"], 0.75)
    np.testing.assert_allclose(out["variance"], 2500)
    out = off_axis_projection(grid, [1.5, 1, 2], [0, 0, -1], [3, 2], 1, (3, 2))
    np.testing.assert_allclose(out["mean"], x[::-1, :, 0] + 10 * y[:, :, 0] + 150)
    np.testing.assert_allclose(out["peak_depth"], 0.25)


def test_transfer_requires_a_rate_per_length(grid):
    field = grid["values"]
    grid.update(emissivity=field, opacity=field)
    with pytest.raises(units.UnitsException):
        ray_transfer(grid, [0, 0, 0], [1, 1, 1])
    grid["opacity"] = SimArray(-np.ones_like(np.asarray(field)), "kpc^-1")
    with pytest.raises(ValueError):
        ray_transfer(grid, [0, 0, 0], [1, 1, 1])


def test_multi_grid_density_and_weight_use_their_physical_columns(grid):
    grid["density"] = SimArray([[[5.0], [7.0]]], "Msol kpc^-3")
    a, b = [0, 0.5, 0.5], [3, 0.5, 0.5]
    r = grid_ray({"density": grid, "weight": grid}, a, b, field="density", weight_field="weight")
    np.testing.assert_allclose(r["integral"].in_units("Msol kpc^-2"), 19)
    np.testing.assert_allclose(r["mean"].in_units("Msol kpc^-3"), 34 / 6)
    other = grid_ray({"temp": grid}, a, b, field="temp")
    np.testing.assert_allclose(other["integral"].in_units("K kpc"), 9)


def test_replay_grid_measurements():
    sim = pynbody.new(gas=2)
    sim["pos"] = SimArray([[0.5] * 3, [1.5, 0.5, 0.5]], "kpc")
    sim["mass"] = SimArray([1.0, 2.0], "Msol")
    x, y, z = [Bin1D(a, edges=[0, 1, 2] if a == "x" else [0, 1]) for a in "xyz"]
    src = ParticleDeposit(x @ y @ z)
    calc = Pipeline(
        {
            "ray": GridRay(SimArray([0, 500, 500], "pc"), [2, 0.5, 0.5], field="density", source=src),
            "slab": OffAxisProjection([1, 0.5, 0.5], [1, 0, 0], 0.5, "2000 pc", (1, 2), field="density", source=src),
        }
    )
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(CalculatorBase.from_key(calc.signature_key)(sim)))
    np.testing.assert_allclose(data["ray"]["integral"].in_units("Msol kpc^-2"), 3)
    np.testing.assert_allclose(data["slab"]["integral"], 3)


@pytest.mark.parametrize("start,end", [([0] * 3, [0] * 3), ([0], [1]), ([np.inf] * 3, [1] * 3)])
def test_invalid_ray(grid, start, end):
    with pytest.raises(ValueError):
        grid_ray(grid, start, end)


def test_invalid_grid_and_view(grid):
    with pytest.raises(ValueError):
        off_axis_projection(grid, [1, 0.5, 0.5], [1, 0, 0], 1, 1, 2, north=[1, 0, 0])
    with pytest.raises(ValueError):
        off_axis_projection(grid, [1, 0.5, 0.5], [1, 0, 0], 1, -1, 2)
    with pytest.raises(ValueError):
        grid_ray(grid | {"axes": ("x", "x", "z")}, [0] * 3, [1] * 3)
    grid["weight"][0, 0, 0] = -1
    with pytest.raises(ValueError):
        grid_ray(grid, [0] * 3, [1] * 3, weight_field="weight")


@pytest.mark.parametrize("projection", [False, True])
def test_distinct_thin_cell_survives_ray_intersections(projection):
    grid = {"axes": tuple("xyz"), "edges": ([0, 1], [0, 1], [0, 1e-15, 1]), "values": np.array([[[1e15, 0.0]]])}
    if projection:
        result = off_axis_projection(grid, [0.5] * 3, [0, 0, 1], 1, 1, 1)
    else:
        result = grid_ray(grid, [0.5, 0.5, 0], [0.5, 0.5, 1])
    np.testing.assert_allclose(result["integral"], 1.0)


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("projection", [False, True])
@pytest.mark.parametrize("origin", [0.0, 1024.0])
def test_adjacent_float_faces_still_enclose_a_cell(direction, projection, origin):
    lo = np.nextafter(origin + 0.5, np.inf)
    hi = np.nextafter(lo, np.inf)
    grid = {
        "axes": tuple("xyz"),
        "edges": ([0, 1], [0, 1], [origin, lo, hi, origin + 1]),
        "values": np.array([[[0.0, 1 / (hi - lo), 0.0]]]),
    }
    if projection:
        result = off_axis_projection(grid, [0.5, 0.5, origin + 0.5], [0, 0, direction], 1, 1, 1)
    else:
        start, end = [0.5, 0.5, origin], [0.5, 0.5, origin + 1]
        result = grid_ray(grid, start, end) if direction > 0 else grid_ray(grid, end, start)
        np.testing.assert_array_equal(result["indices"][:, 2], np.arange(3)[::direction])
    np.testing.assert_allclose(result["integral"], 1.0)
