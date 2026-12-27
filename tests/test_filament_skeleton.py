"""Geometric, differential and topological tests for spatial filament networks."""

import numpy as np
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.imaging.image import ImageData
from pynbodyext.properties import (
    clump_tree,
    filament_distance,
    filament_frame,
    filament_graph,
    filament_skeleton,
    grid_clumps,
    match_filaments,
)


def grid(data, *, periodic=False, axes=None, step=1):
    dim = data.ndim
    return {
        "axes": tuple(axes or "xyz"[:dim]),
        "edges": tuple(SimArray((np.arange(n + 1) - 0.5) * step * 1000, "pc") for n in data.shape),
        "density": SimArray(data, "Msol kpc^-" + str(dim)),
        "periodic": periodic,
    }


@pytest.mark.parametrize("dim", [2, 3])
def test_cross_prunes_only_short_terminal_arms_and_rebuilds_degrees(dim):
    data = np.zeros((13,) * dim)
    data[(slice(1, 12), 6) + (6,) * (dim - 2)] = 1
    data[(6, slice(4, 11)) + (6,) * (dim - 2)] = 1
    a = filament_skeleton(grid(data), 1)
    assert len(a["length"]) == 4
    assert np.sum(a["degree"] == 4) == 1
    assert np.sum(a["degree"] == 1) == 4
    assert not np.any(a["critical"] == "saddle")
    np.testing.assert_allclose(sorted(a["length"]), [2, 4, 5, 5])
    b = filament_skeleton(grid(data), 1, min_length="2500 pc")
    np.testing.assert_allclose(sorted(b["length"]), [4, 5, 5])
    assert b["degree"].max() == 3 and len(b["links"]) == 14
    assert np.all(b["component"] == 0)
    assert (b["degree"][b["ends"]] == 1).sum() == 3


def test_periodic_loop_distance_and_longitudinal_coordinate():
    a = np.zeros((11, 9))
    a[:, 0] = 2
    g = filament_skeleton(grid(a, periodic=True), "1 Msol kpc^-2")
    assert g["closed"].tolist() == [True]
    assert np.all(g["degree"] == 2)
    np.testing.assert_allclose(g["length"].in_units("pc"), 11000)
    np.testing.assert_array_equal(abs(g["winding"]), [[1, 0]])
    q = filament_distance(g, [[10.75, 8.9], [-22.25, -0.1]])
    np.testing.assert_allclose(q["distance"], 0.1)
    np.testing.assert_allclose(q["offset"], [[0, -0.1]] * 2, atol=1e-12)
    np.testing.assert_allclose(q["s"][0], q["s"][1])
    f = filament_frame(g)
    np.testing.assert_allclose(f["curvature"], 0)
    assert f["ds"].sum().item() == pytest.approx(11)


def test_image_row_order_units_and_grid_clump_selection():
    a = np.zeros((9, 6))
    a[1:8, 2] = 3
    im = ImageData(a.T, extent=(-500, 8500, -500, 5500), x_units="pc", y_units="pc", units="K")
    g = filament_skeleton(im, "2 K")
    np.testing.assert_allclose(g["vertices"], np.column_stack([np.arange(1, 8), [2] * 7]))
    assert g["axes"] == ("x", "y")
    volume = grid(np.zeros((9, 6, 4)))
    volume["density"][:, :, 2] = a
    volume["density"][1:8, 5, 2] = 5
    groups = clump_tree(grid_clumps(volume, [2]))
    h = filament_skeleton(volume, 2, mask=groups.mask(groups.roots[0]))
    np.testing.assert_allclose(h["vertices"][:, :2], g["vertices"])
    np.testing.assert_allclose(h["vertices"][:, 2], 2)


@pytest.mark.parametrize("dim", [2, 3])
def test_gaussian_ridge_has_subcell_center_and_physical_scale(dim):
    p = np.indices((28,) * dim)
    center = np.array([13.26, 11.72])[: dim - 1]
    r2 = sum((coord - c) ** 2 for coord, c in zip(p[1:], center, strict=True))
    a = 4 + 10 * np.exp(-r2 / 8)
    g = filament_skeleton(grid(a, step=0.25), 5, method="ridge", scales=SimArray([250, 500, 1000], "pc"))
    assert g["method"] == "ridge"
    assert len(g["length"]) == 1
    np.testing.assert_allclose(g["length"], [6.75], atol=0.03)
    np.testing.assert_allclose(g["vertices"][:, 1:], np.tile(center * 0.25, (28, 1)), atol=0.02)
    assert np.all(np.isin(g["scale"], [0.5, 1]))
    assert np.all(g["response"] > 0)


def test_superlevel_persistence_pairs_prominence_not_node_degree():
    field = np.zeros((9, 5))
    field[1:8, 2] = [10, 8, 4, 3, 5, 6, 8]
    g = filament_skeleton(grid(field), 1, method="persistence", persistence=5)
    np.testing.assert_allclose(g["length"], [6])
    assert g["critical"].tolist().count("maximum") == 2
    s = g["critical"] == "saddle"
    np.testing.assert_allclose(g["vertices"][s], [[4, 2]])
    np.testing.assert_array_equal(g["degree"][s], [2])
    np.testing.assert_allclose(g["pairs"]["persistence"], [5])
    h = filament_skeleton(grid(field), 1, method="persistence", persistence=5.01)
    assert not len(h["links"])


def test_exact_segments_match_both_directions_and_keep_unmatched():
    g = filament_graph([[0, 0], [10, 0], [1, 5], [4, 5]], [[0, 1], [2, 3]])
    h = filament_graph([[10, 0.25], [5, 0.25], [0, 0.25]], [[0, 1], [1, 2]])
    q = filament_distance(g, SimArray([[2180, 500], [11800, 0]], "pc"))
    np.testing.assert_allclose(q["distance"], [0.5, 1.8])
    np.testing.assert_allclose(q["s"], [2.18, 10])
    a = match_filaments(g, h, tolerance=0.5, spacing=0.4)
    np.testing.assert_array_equal(a["match"], [0, -1])
    assert a["reversed"][0] and a["mutual"][0]
    np.testing.assert_allclose(a["offset"][0], [0, 0.25], atol=1e-12)
    np.testing.assert_allclose(a["coverage"][0], [1, 1])
    assert np.isnan(a["distance"][1])


def test_ppv_and_nonspatial_fields_rejected():
    with pytest.raises(ValueError, match="spatial|PPV"):
        filament_skeleton(grid(np.ones((6, 7, 8)), axes=("x", "y", "velocity")), 1)
    with pytest.raises(units.UnitsException):
        filament_skeleton(grid(np.ones((6, 7))), "1 K")
    with pytest.raises(ValueError, match="uniform"):
        d = grid(np.ones((6, 7)))
        d["edges"][0][1] += 30
        filament_skeleton(d, 1)


def test_corner_junction_has_no_spurious_triangle_but_rings_survive():
    a = np.zeros((9, 9, 9))
    a[1:4, 3, 3] = 1
    a[4, 4:8, 3] = 1
    a[4, 3, 4:8] = 1
    g = filament_skeleton(grid(a), 1)
    assert (g["degree"] == 1).sum() == 3
    assert (g["degree"] == 3).sum() == 1
    assert len(g["length"]) == 3
    assert len(g["links"]) == len(g["vertices"]) - 1
    ring = np.zeros_like(a)
    ring[1:8, [1, 7], 4] = 1
    ring[[1, 7], 1:8, 4] = 1
    h = filament_skeleton(grid(ring), 1)
    assert h["closed"].tolist() == [True]
    assert len(h["links"]) == len(h["vertices"])


def test_three_cell_periodic_cycle_is_not_a_local_face():
    x = np.zeros((3, 5, 6))
    x[:, 2, 2] = 1
    g = filament_skeleton(grid(x, periodic=True), 0.5)
    assert g["closed"].tolist() == [True]
    np.testing.assert_allclose(g["length"], 3)


def test_mask_support_and_edge_flags_follow_smoothing_footprint():
    a = np.zeros((64, 32))
    a[:, 16] = 1
    a[14, :] = np.nan  # A complete missing row cannot be bypassed in the transverse direction.
    g = filament_skeleton(grid(a), 0.05, scales=1)
    assert g["masked_cells"] == 32
    assert not np.any(g["cell"][:, 0] == 14)
    assert g["boundary"][g["cell"][:, 0] == 2].all()
    assert g["boundary"][g["cell"][:, 0] == 12].all()
    assert not g["boundary"][g["cell"][:, 0] == 32].any()
