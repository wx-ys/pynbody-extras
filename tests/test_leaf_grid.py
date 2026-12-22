"""Independent checks of sparse three-dimensional leaf geometry and transport."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.fields import ParticleDeposit, sample_grid
from pynbodyext.properties.grid_rays import grid_ray
from pynbodyext.properties.leaf_grid import LeafGrid, leaf_deposit, leaf_gradient, leaf_ray, leaf_sample


@pytest.fixture
def gas():
    snap = pynbody.new(gas=6)
    snap.properties.update(a=0.5, h=0.5)
    snap["pos"] = SimArray(
        np.array([[0.1, 0.1, 0.1], [0.3, 0.1, 0.1], [0.75, 0.25, 0.25], [1, 0.25, 0.25], [2, 2, 2], [-0.5, 0.25, 0.25]])
        * 1000,
        "pc a h^-1",
    )
    snap["mass"] = SimArray([1.0, 2, 3, 4, 5, 6], "Msol")
    snap["vel"] = SimArray(np.arange(18).reshape(6, 3) * 1e3, "m s^-1")
    snap["temp"] = SimArray(np.arange(1, 7) * 1e4, "K")
    snap["smooth"] = SimArray(np.full(6, 750.0), "pc")
    return snap


def adaptive(sim, **kwargs):
    return LeafGrid([0] * 3, [2] * 3, max_particles=1, max_depth=3, fields=("temp", "vel"), **kwargs)(sim)


def test_conservation_nested_faces_and_replay(gas):
    lo = SimArray([0] * 3, "pc")
    node = LeafGrid(lo, [2] * 3, max_particles=1, max_depth=3, fields=["temp", "vel"])
    lo[:] = 10
    codec = ValueCodec(portable_only=True)
    tree = codec.decode(codec.encode(CalculatorBase.from_key(Pipeline({"tree": node}).signature_key)(gas)))["tree"]
    assert tree["parent"][0] == -1
    children = tree["first_child"]
    for i in np.flatnonzero(children >= 0):
        np.testing.assert_array_equal(tree["parent"][children[i] : children[i] + 8], i)
    assert len(tree["mass"]) == 22
    assert tree["volume"].sum().in_units("kpc^3") == pytest.approx(8)
    assert tree["count"].sum() == 5
    assert tree["mass"].sum() == pytest.approx(15)
    assert (tree["density"] * tree["volume"]).sum() == pytest.approx(15)
    q = leaf_sample(tree, gas["pos"], field="temp")
    np.testing.assert_array_equal(q["inside"], [True] * 5 + [False])
    np.testing.assert_allclose(q["values"], [1e4, 2e4, 3e4, 4e4, 5e4, np.nan])
    np.testing.assert_array_equal(tree["level"][q["index"][:5]], [3, 3, 2, 1, 1])
    np.testing.assert_allclose(leaf_sample(tree, [0.75, 0.25, 0.25], field="vel")["values"], [6, 7, 8])
    assert np.isnan(tree["temp"][tree["count"] == 0]).all()
    # Each leaf side is tiled exactly once, including the 2:1 and 4:1 interfaces.
    for axis in range(3):
        selected = tree["face_axis"] == axis
        for side in range(2):
            ids = tree["face_pairs"][selected, side]
            areas = np.bincount(ids, weights=tree["face_area"][selected], minlength=len(tree["mass"]))
            width = np.asarray(tree["width"][:, axis])
            boundary = np.asarray(tree["center"][:, axis]) + (0.5 - side) * width
            np.testing.assert_allclose(areas, np.where(boundary == 2 * (1 - side), 0, width**2))


@pytest.mark.parametrize("method", ["ngp", "sph"])
def test_uniform_limit_and_extra_deposition(gas, method):
    tree = LeafGrid([0] * 3, [2] * 3, max_depth=1, min_depth=1, fields=("temp",), method=method)(gas)
    # Bin1D bare edges are native pc a/h, while LeafGrid bare lengths are physical kpc.
    x, y, z = [Bin1D(a, edges=[0, 1000, 2000]) for a in "xyz"]
    mass = ParticleDeposit(x @ y @ z, method=method)(gas)
    expected = ParticleDeposit(x @ y @ z, "temp", method=method, weight_field="mass")(gas)
    np.testing.assert_allclose(tree["density"].reshape(2, 2, 2), mass["density"])
    np.testing.assert_allclose(tree["temp"].reshape(2, 2, 2), expected["values"])
    smooth = gas["smooth"] if method == "sph" else None
    output = leaf_deposit(tree, gas["pos"], gas["vel"], weights=gas["mass"], smooth=smooth)
    np.testing.assert_allclose(output["weight"], tree["mass"])
    np.testing.assert_allclose(
        np.nansum(output["values"].in_units("km s^-1") * np.asarray(output["weight"])[:, None], axis=0), [120, 135, 150]
    )
    q = leaf_sample(tree, gas["pos"], field="density")
    np.testing.assert_allclose(q["values"], sample_grid(mass, gas["pos"], field="density", method="ngp"))
    start, end = [-1, 0.25, 0.25], [3, 1.75, 1.75]
    r = leaf_ray(tree, start, end)
    regular = grid_ray(mass, start, end, field="density")
    for key in ("entry", "exit", "length", "mean", "integral", "coverage"):
        np.testing.assert_allclose(r[key], regular[key])


def test_coarse_fine_intersection_clipping_and_mask(gas):
    tree = adaptive(gas)
    a, b = [-1, 0.1, 0.1], [3, 0.1, 0.1]
    r = leaf_ray(tree, a, b)
    np.testing.assert_allclose(r["length"], [0.25, 0.25, 0.5, 1])
    np.testing.assert_allclose(r["integral"].in_units("Msol kpc^-2"), 1 * 16 + 2 * 16 + 3 * 4 + 4)
    np.testing.assert_allclose(r["exit"][:-1], r["entry"][1:])
    assert r["coverage"] == pytest.approx(0.5)
    assert r["peak_depth"] == pytest.approx(1.375)
    rev = leaf_ray(tree, b, a)
    np.testing.assert_array_equal(r["indices"], rev["indices"][::-1])
    masked = np.ma.array(tree["mass"], mask=tree["mass"] == 2)
    masked.units = units.Msol
    tree["masked"] = masked
    m = leaf_ray(tree, a, b, field="masked")
    assert m["valid"].tolist() == [True, False, True, True]
    assert m["coverage"] == pytest.approx(1.75 / 4)
    assert not leaf_sample(tree, [0.3, 0.1, 0.1], field="masked")["valid"]
    off = leaf_ray(tree, [3] * 3, [4] * 3)
    assert off["length"].size == 0 and np.isnan(off["integral"])


def test_random_rays_face_and_corner_ties(gas):
    tree = adaptive(gas)
    lo = np.asarray(tree["center"]) - np.asarray(tree["width"]) / 2
    hi = lo + np.asarray(tree["width"])
    for a, b in np.random.default_rng(45).uniform(-1, 3, (60, 2, 3)):
        t1, t2 = (lo - a) / (b - a), (hi - a) / (b - a)
        expected = np.maximum(
            0, np.minimum(1, np.maximum(t1, t2).min(axis=1)) - np.maximum(0, np.minimum(t1, t2).max(axis=1))
        ) * np.linalg.norm(b - a)
        r = leaf_ray(tree, a, b)
        assert len(r["length"]) == np.count_nonzero(expected)
        np.testing.assert_allclose(r["length"], expected[r["indices"]], atol=2e-14)
    for a, b in [([0] * 3, [2] * 3), ([1, 0, 1], [1, 2, 1]), ([2, 2, 0], [2, 2, 2])]:
        r = leaf_ray(tree, a, b)
        assert r["coverage"] == pytest.approx(1)
        q = leaf_sample(tree, (r["entry"] + r["exit"]) / 2)
        np.testing.assert_array_equal(r["indices"], q["index"])


def test_periodic_images_cover_multiple_boxes(gas):
    tree = adaptive(gas, periodic=True)
    assert tree["mass"].sum() == pytest.approx(21)
    q = leaf_sample(tree, [[2, 2, 2], [0, 0, 0], [-2] * 3])
    assert len(np.unique(q["index"])) == 1
    r = leaf_ray(tree, [-2, 0.1, 0.1], [4, 0.1, 0.1])
    assert r["coverage"] == pytest.approx(1)
    assert r["length"].sum() == pytest.approx(6)
    np.testing.assert_allclose(r["exit"][:-1], r["entry"][1:])
    assert r["integral"] == pytest.approx(3 * float(leaf_ray(tree, [0, 0.1, 0.1], [2, 0.1, 0.1])["integral"]))


def test_parallel_periodic_boundary_uses_point_ownership(gas):
    tree = LeafGrid([0.0] * 3, [0.1] * 3, min_depth=2, periodic=True)(gas)
    r = leaf_ray(tree, [0, 0.5, 0.02], [0.1, 0.5, 0.02])
    sample = leaf_sample(tree, (r["exit"] + r["entry"]) / 2)
    np.testing.assert_array_equal(r["indices"], sample["index"])


def test_gradients_at_adaptive_interfaces(gas):
    tree = adaptive(gas)
    jac = np.array([[2, -3, 4], [4, 1, -1], [1, 2, 3]])
    tree["flow"] = SimArray(8 + np.asarray(tree["center"]) @ jac.T, "km s^-1")
    result = leaf_gradient(tree, field="flow")
    assert result["valid"].all()
    np.testing.assert_allclose(
        result["gradient"].in_units("km s^-1 kpc^-1"), np.broadcast_to(jac, result["gradient"].shape), atol=1e-13
    )
    tree["scalar"] = tree["flow"][:, 0]
    scalar = leaf_gradient(tree, field="scalar")
    np.testing.assert_allclose(scalar["gradient"], result["gradient"][:, 0, :])
    with pytest.warns(UserWarning, match="no particles"):
        empty = LeafGrid([0] * 3, [2] * 3, max_depth=0)(gas[:0])
    assert empty["volume"].tolist() == [8.0]
    assert empty["density"][0] == 0
    assert not leaf_gradient(empty)["valid"].any()


def test_unresolved_kernel_and_coincident_particles(gas):
    gas["pos"][:] = [250, 250, 250]
    gas["smooth"][:] = 1e-6
    tree = adaptive(gas, method="sph")
    assert tree["mass"].sum() == pytest.approx(21)
    assert len(tree["mass"]) == 22
    with pytest.raises(ValueError):
        leaf_deposit(tree, gas["pos"], gas["mass"], weights=-gas["mass"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_particles": 0},
        {"min_depth": 2, "max_depth": 1},
        {"max_depth": True},
        {"fields": "temp"},
        {"fields": ("mass",)},
        {"method": "bad"},
        {"periodic": 1},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        LeafGrid([0] * 3, [1] * 3, **kwargs)


@pytest.mark.data
def test_sparse_halo_stores_fewer_bytes_than_dense_fields_at_equal_finest_width(subfind):
    subfind.physical_units()
    halo = subfind.halos()[0]
    with pynbody.analysis.halo.center(halo, mode="com", with_velocity=False):
        gas = halo.gas
        tree = LeafGrid([-128] * 3, [128] * 3, max_particles=8, max_depth=8, fields=("temp", "vel"))(gas)
        occupied = leaf_sample(tree, gas["pos"])
        m = np.asarray(gas["mass"].in_units("Msol"), dtype=float)[occupied["inside"]]
        np.testing.assert_allclose(tree["mass"].sum(), m.sum(), rtol=2e-6)
        np.testing.assert_array_equal(
            np.bincount(occupied["index"][occupied["inside"]], minlength=len(tree["mass"])), tree["count"]
        )
        dense_cells = 8 ** int(tree["level"].max())
        # Retained arrays including geometry, compared with just the six
        # columns of a dense result (mass, density, temperature and velocity).
        retained = sum(a.nbytes for a in tree.values() if isinstance(a, np.ndarray))
        assert retained < dense_cells * 6 * np.dtype(float).itemsize


def test_uniform_limit_with_unresolved_sph_kernel(gas):
    gas["smooth"][:] = 0.01
    tree = LeafGrid([0] * 3, [2] * 3, min_depth=2, max_depth=2, method="sph")(gas)
    x, y, z = [Bin1D(a, edges=np.arange(5) * 500) for a in "xyz"]
    mass = ParticleDeposit(x @ y @ z, method="sph")(gas)
    expected = sample_grid(mass, tree["center"], field="density", method="ngp")
    np.testing.assert_allclose(tree["density"], expected)


def test_rectangular_adaptive_coverage_and_budget(gas):
    tree = LeafGrid([-1, -2, -3], [1, 2, 3], max_particles=1, max_depth=5, periodic=True)(gas)
    assert tree["volume"].sum() == pytest.approx(48.0)
    for axis in range(3):
        select = tree["face_axis"] == axis
        for side in range(2):
            area = np.bincount(tree["face_pairs"][select, side], weights=tree["face_area"][select])
            np.testing.assert_allclose(area, tree["volume"] / tree["width"][:, axis])
    for a, b in np.random.default_rng(89).uniform(-8, 8, (20, 2, 3)):
        r = leaf_ray(tree, a, b)
        assert r["coverage"] == pytest.approx(1)
        q = leaf_sample(tree, (r["entry"] + r["exit"]) / 2)
        np.testing.assert_array_equal(r["indices"], q["index"])
    with pytest.raises(ValueError, match="max_leaves"):
        LeafGrid([0] * 3, [2] * 3, max_particles=1, max_leaves=8)(gas)


def test_invalid_arrays(gas):
    tree = adaptive(gas)
    with pytest.raises(ValueError):
        LeafGrid([0] * 3, [1, 0, 1])
    with pytest.raises(ValueError):
        leaf_sample(tree, [0, 1])
    with pytest.raises(ValueError):
        leaf_ray(tree, [0] * 3, [0] * 3)
    with pytest.raises(ValueError):
        leaf_ray(tree, [0] * 3, [2] * 3, field="vel")
    with pytest.raises(ValueError):
        leaf_deposit(tree, gas["pos"], gas["mass"][:1])


def test_deposit_rejects_nested_units_in_values_vectors_and_weights(gas):
    tree = adaptive(gas)
    pos = [[0.1] * 3] * 2
    speed = [SimArray(500.0, "m s^-1"), SimArray(1.5, "km s^-1")]
    for values, weights in ((speed, None), ([[0, v] for v in speed], None), ([1, 2], speed)):
        with pytest.raises(ValueError, match="unit"):
            leaf_deposit(tree, pos, values, weights=weights)
    wrapped = np.ma.array(SimArray([500.0, 1500.0], "m s^-1"), mask=False)
    output = leaf_deposit(tree, pos, wrapped)
    assert output["values"].sum().in_units("km s^-1") == pytest.approx(2.0)
