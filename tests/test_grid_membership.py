"""Independent controls for inclusive cuts and the cell addressed by a group ID."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import (
    FilamentSkeleton,
    GridClumps,
    IsoSurface,
    ParticleDeposit,
    clump_tree,
    grid_clump_catalogue,
    grid_clumps,
    iso_surface,
)

DENSITY = "Msol kpc^-3"


def grid(values, origin=0.0):
    return {
        "density": SimArray(values, DENSITY),
        "axes": tuple("xyz"),
        "edges": tuple(SimArray(np.arange(n + 1) + origin, "kpc") for n in np.shape(values)),
    }


def deposit():
    x, y, z = [Bin1D(k, edges=[0, 1, 2]) for k in "xyz"]
    return ParticleDeposit(x @ y @ z)


def test_direct_and_replayed_cuts_promote_before_scaling_at_an_inclusive_bridge():
    field = grid(np.array([2.0, 1.0, 2.0])[:, None, None])
    cuts = SimArray(np.array([0.1, 0.2], dtype=np.float32), "10 " + DENSITY)
    expected = np.asarray(cuts, float) * 10
    plan = GridClumps(cuts, source=deposit())
    direct = grid_clumps(field, cuts)
    cuts[:] = 0
    for groups in (direct, plan.process(field), CalculatorBase.from_key(plan.signature_key).process(field)):
        np.testing.assert_array_equal(groups["thresholds"], expected)
        np.testing.assert_array_equal(groups["labels"][:, :, 0, 0], [[1, 0, 2], [0, 0, 0]])
    np.testing.assert_array_equal(grid_clumps(field, [1, 2])["labels"][:, :, 0, 0], [[1, 1, 1], [2, 0, 3]])


def test_complete_masked_threshold_wrapper_retains_scale():
    field = grid(np.array([6, 1, 6])[:, None, None])
    cuts = np.ma.array(SimArray([0.5], "10 " + DENSITY), mask=False)
    np.testing.assert_array_equal(grid_clumps(field, cuts)["count"], [1, 1])
    cuts.mask[:] = True
    with pytest.raises(ValueError, match="masked"):
        grid_clumps(field, cuts)


@pytest.mark.parametrize("reverse", [True, False])
def test_epoch_specific_cuts_survive_joint_execution_and_replay(reverse):
    sim = pynbody.new(gas=8)
    sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    sim["pos"][:] = np.indices((2, 2, 2)).reshape(3, -1).T + 0.5
    sim["mass"][:] = [3] * 4 + [1] * 4
    mass = deposit()
    nodes = {}
    clock = pynbody.new(gas=1)
    for key, epoch in (("early", 0.5), ("late", 1.0)):
        clock.properties["a"] = epoch
        nodes[key] = IsoSurface(SimArray(0.25, "a^-3 " + DENSITY, sim=clock), source=mass)
        nodes[key + "_groups"] = GridClumps(SimArray([0.25], "a^-3 " + DENSITY, sim=clock), source=mass)
    clock.properties["a"] = 0.25
    assert nodes["late"].signature_key != nodes["early"].signature_key
    assert nodes["late_groups"].signature_key != nodes["early_groups"].signature_key
    plan = Pipeline(dict(reversed(nodes.items())) if reverse else nodes)
    for calc in (plan, CalculatorBase.from_key(plan.signature_key)):
        result = calc(sim)
        np.testing.assert_allclose([result[key]["area"] for key in ("late", "early")], [0, 1])
        assert result["early_groups"]["count"].tolist() == [4]
        assert result["late_groups"]["count"].tolist() == [8]


def test_field_and_cut_have_independent_calibrations():
    field = grid(np.broadcast_to(np.array([1.0, 3.0])[:, None, None], (2, 2, 2)))
    a, b = pynbody.new(gas=1), pynbody.new(gas=1)
    a.properties["a"], b.properties["a"] = 0.5, 1.0
    field["density"] = SimArray(np.asarray(field["density"]), "a^-3 " + DENSITY, sim=a)
    for sim in (b, None):
        assert iso_surface(field, SimArray(2.0, DENSITY, sim=sim))["area"] == 0
    np.testing.assert_allclose(iso_surface(field, 2)["area"], 1)
    np.testing.assert_allclose(iso_surface(field, "16 Msol kpc^-3")["area"], 1)
    assert grid_clumps(field, [2])["count"].tolist() == [4]
    groups = grid_clumps(field, SimArray([2.0], DENSITY, sim=b))
    np.testing.assert_allclose(grid_clump_catalogue(groups, field)["mass"], [128])


def test_clump_tree_owns_membership_at_each_level():
    field = grid(np.array([3, 1, 2])[:, None, None])
    groups = grid_clumps(field, [1, 2])
    tree = clump_tree(groups)
    groups["labels"][:] = 0
    groups["level"][:] = 0
    assert tree.children(1) == (2, 3)
    np.testing.assert_array_equal(tree.mask(2).ravel(), [True, False, False])


def transpose(field):
    return dict(field, axes=tuple("yxz"), density=field["density"].swapaxes(0, 1))


def test_equal_sized_axes_cannot_exchange_members_during_portable_replay():
    field = grid(np.array([[1.0, 10], [2, 3]])[:, :, None])
    codec = ValueCodec(portable_only=True)
    groups = codec.decode(codec.encode(grid_clumps(field, [5])))
    swapped = transpose(field)
    with pytest.raises(ValueError, match="grid"):
        grid_clump_catalogue(groups, swapped)
    for current, labels in [(field, groups), (swapped, grid_clumps(swapped, [5]))]:
        cat = grid_clump_catalogue(labels, current, min_mass=5)
        np.testing.assert_allclose(cat["center"], [[0.5, 1.5, 0.5]])
        assert cat["mass"].tolist() == [10] and cat["selected_count"] == 1


def test_skeleton_checks_group_grid_before_extracting_a_mask():
    field = grid(np.zeros((9, 9, 3)))
    field["density"][1:8, 4, 1] = 1
    groups = grid_clumps(field, [0.5])
    mass = deposit()
    node = FilamentSkeleton(0.5, group=1, source=mass & GridClumps([0.5], source=mass))
    with pytest.raises(ValueError, match="grid"):
        node.process((transpose(field), groups))
    for current in (field, transpose(field)):
        assert node.process((current, grid_clumps(current, [0.5])))["length"].tolist() == [6]
    with pytest.raises(ValueError, match="masked"):
        node.process((field, dict(groups, labels=np.ma.array(groups["labels"], mask=True))))


@pytest.mark.parametrize(("origin", "shift"), [(0, 1e-5), (1e8, 1e-5), (1e12, 1.0)])
def test_cell_alignment_tolerance_does_not_grow_with_the_origin(origin, shift):
    field = grid(np.ones((2, 1, 1)), origin)
    groups = grid_clumps(field, [0.5])
    moved = dict(field, edges=tuple(e + shift for e in field["edges"]))
    with pytest.raises(ValueError, match="grid"):
        grid_clump_catalogue(groups, moved)
    with pytest.raises(ValueError, match="grid"):
        grid_clump_catalogue(groups, field, temperature=dict(moved, values=SimArray(np.ones((2, 1, 1)), "K")))
    equivalent = dict(field, edges=tuple(e.in_units("pc") for e in field["edges"]))
    np.testing.assert_allclose(grid_clump_catalogue(groups, equivalent)["mass"], [2])


@pytest.mark.parametrize(
    "volume",
    [
        SimArray([2], "km s^-1"),
        SimArray([2, 2], "kpc^3"),
        SimArray(2, "kpc^3"),
        np.ma.array(SimArray([2], "kpc^3"), mask=True),
        np.array([2.0]),
    ],
)
def test_volume_is_one_complete_physical_measurement_per_group(volume):
    field = grid(np.array([10, 1])[:, None, None])
    groups = grid_clumps(field, [1])
    with pytest.raises((ValueError, units.UnitsException)):
        grid_clump_catalogue(dict(groups, volume=volume), field)


def test_volume_can_be_stored_in_another_unit():
    field = grid(np.array([10, 1])[:, None, None])
    groups = grid_clumps(field, [1])
    groups["volume"] = SimArray([2e9], "pc^3")
    np.testing.assert_allclose(grid_clump_catalogue(groups, field)["mass"], [11])


def test_adjacent_representable_position_must_not_hide_a_whole_cell_shift():
    field = grid(np.ones((2, 1, 1)), 2.0**52)
    groups = grid_clumps(field, [1])
    # At this origin the next float is a full cell away.
    shifted = dict(field, edges=tuple(e + 1.0 for e in field["edges"]))
    with pytest.raises(ValueError, match="grid"):
        grid_clump_catalogue(groups, shifted)


def test_detached_layout_is_required_only_for_combining_with_a_grid():
    field = grid(np.array([10, 1])[:, None, None])
    groups = grid_clumps(field, [5])
    old = {key: value for key, value in groups.items() if key not in ("grid_edges", "grid_axes")}
    assert clump_tree(old).mask(1).sum() == 1
    with pytest.raises(ValueError, match="grid"):
        grid_clump_catalogue(old, field)
    field["edges"][0][0] = -1
    assert groups["grid_edges"][0][0] == 0
    with pytest.raises(ValueError, match="grid"):
        grid_clump_catalogue(groups, field)


def test_complete_masked_spatial_field_keeps_its_density_unit():
    field = grid(np.broadcast_to(np.array([1.0, 3.0])[:, None, None], (2, 2, 2)))
    field["density"] = np.ma.array(field["density"], mask=False)
    np.testing.assert_allclose(iso_surface(field, SimArray(2.0, DENSITY))["area"], 1)


@pytest.mark.parametrize("cut", [np.array(2.0), SimArray(2.0, DENSITY)])
def test_iso_level_cannot_change_after_signing(cut):
    field = grid(np.broadcast_to(np.array([1.0, 3.0])[:, None, None], (2, 2, 2)))
    plan = IsoSurface(cut, source=deposit())
    key = plan.signature_key
    cut[...] = 4.0
    for node in (plan, CalculatorBase.from_key(key)):
        with pytest.raises(ValueError, match="read-only"):
            node.level[...] = 4.0
        assert node.signature_key == key
        np.testing.assert_allclose(node.process(field)["area"], 1.0)


@pytest.mark.parametrize("cuts", [SimArray([2.0], DENSITY), [SimArray(2.0, DENSITY)]])
def test_clump_quantities_are_read_only_after_signing(cuts):
    plan = GridClumps(cuts, source=deposit())
    key = plan.signature_key
    for node in (plan, CalculatorBase.from_key(key)):
        with pytest.raises(ValueError, match="read-only"):
            node.thresholds[0][...] = 4.0
        assert node.signature_key == key


@pytest.mark.parametrize("reserved", [0, -1])
def test_unassigned_cells_are_never_a_group(reserved):
    result = grid_clumps(grid(np.array([0.0, 3.0])[:, None, None]), [1, 2])
    tree = clump_tree(result)
    np.testing.assert_array_equal(tree.mask(2).ravel(), [False, True])
    for method in (tree.mask, tree.children, tree.ancestors):
        with pytest.raises(ValueError, match="group"):
            method(reserved)
