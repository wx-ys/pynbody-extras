"""Independent topology, scale, orientation and projection controls."""

from itertools import product

import numpy as np
import pytest
from pynbody.array import SimArray
from scipy.ndimage import label

from pynbodyext.properties import filament_distance, filament_graph, filament_skeleton


def _grid(data):
    return {
        "axes": tuple("xyz"[: data.ndim]),
        "edges": tuple(np.arange(n + 1) - 0.5 for n in data.shape),
        "density": data,
    }


def test_periodic_graph_visits_each_link_once_and_respects_branch_breaks(monkeypatch):
    from pynbodyext.kernels import filaments

    measured = []
    nearest = filaments.minimum_image

    def count(delta, box):
        measured.append(len(delta))
        return nearest(delta, box)

    monkeypatch.setattr(filaments, "minimum_image", count)
    vertices = [[9, 0], [1, 0], [2, 1], [2, 7], [1, 1], [4, 1], [7, 1]]
    links = [[0, 1], [2, 1], [1, 3], [4, 5], [5, 6], [4, 6]]
    graph = filament_graph(vertices, links, boxsize=[10, 8])
    assert sum(measured) == len(links)
    np.testing.assert_array_equal(graph["length"], [2, np.sqrt(2), np.sqrt(2), 10])
    np.testing.assert_array_equal(graph["winding"], [[1, 0], [0, 0], [0, -1], [1, 0]])
    with pytest.raises(ValueError, match="zero physical length"):
        filament_graph([[2, 1], [2, 9]], [[0, 1]], boxsize=[10, 8])


@pytest.mark.parametrize("shape", [(7, 9), (5, 6, 7)])
def test_superlevel_barcode_reproduces_all_independent_component_counts(shape):
    rng = np.random.default_rng(391)
    for a in (rng.normal(size=shape), rng.integers(0, 6, size=shape).astype(float)):
        a.ravel()[1::8] = np.nan
        g = filament_skeleton(_grid(a), -10, method="persistence")
        pairs = g["pairs"]
        births = np.asarray(pairs["peak_value"])
        deaths = np.asarray(pairs["saddle_value"])
        assert np.all(births > deaths)
        for t in np.unique(a[np.isfinite(a)]):
            _, count = label(a >= t, structure=np.ones((3,) * len(shape)))
            alive = np.count_nonzero((births >= t) & (deaths < t))
            assert alive + 1 == count
        np.testing.assert_allclose(births - deaths, pairs["persistence"])
        assert len(g["links"]) == len(g["vertices"]) - 1


@pytest.mark.parametrize("dim", [2, 3])
def test_periodic_merge_of_two_peaks_over_higher_seam_saddle(dim):
    p = np.zeros((12,) * dim)
    p[(slice(None),) + (3,) * (dim - 1)] = [5, 8, 4, 2, 1, 1, 3, 5, 7, 10, 8, 6]
    g = filament_skeleton({**_grid(p), "periodic": True}, 1, method="persistence")
    np.testing.assert_allclose(g["pairs"]["persistence"], [3])
    np.testing.assert_allclose(g["pairs"]["saddle_value"], [5])
    np.testing.assert_allclose(g["length"], [4])


@pytest.mark.parametrize("dim", [2, 3])
def test_curvature_ratio_distinguishes_broad_caps_from_axial_ridges(dim):
    p = np.indices((21,) * dim) - 10
    a = 1000 - 0.25 * p[0] ** 2 - np.sum(p[1:] ** 2, axis=0)
    base = filament_skeleton(_grid(a), 970, method="ridge", scales=1, max_tangent_ratio=0.35)
    mid = (base["cell"][:, 0] > 5) & (base["cell"][:, 0] < 15)
    assert mid.sum() == 9
    np.testing.assert_allclose(base["tangent_ratio"][mid], 0.25, atol=1e-10)
    stricter = filament_skeleton(_grid(a), 970, method="ridge", scales=1, max_tangent_ratio=0.2)
    assert not np.any((stricter["cell"][:, 0] > 5) & (stricter["cell"][:, 0] < 15))


@pytest.mark.parametrize("dim", [2, 3])
def test_noisy_inclined_ridge_with_increasing_resolution(dim):
    rng = np.random.default_rng(310)
    a = np.array([1.0, 0.3, 0.7])[:dim]
    a /= np.linalg.norm(a)
    offset = np.array([0.136, -0.043, 0.163])[:dim]
    errors = []
    for n in (32, 64):
        edges = np.linspace(-10, 10, n + 1)
        x = (edges[1:] + edges[:-1]) / 2
        p = np.stack(np.meshgrid(*([x] * dim), indexing="ij"), axis=-1) - offset
        r2 = np.sum(p * p, axis=-1) - (p @ a) ** 2
        data = np.exp(-r2 / 2) + 0.05 * rng.normal(size=r2.shape)
        grid = {"axes": tuple("xyz"[:dim]), "edges": (edges,) * dim, "density": data}
        g = filament_skeleton(grid, 0.15, method="ridge", scales=[0.75, 1.0, 1.4], min_response=0.15, min_length=0.5)
        q = filament_distance(g, np.linspace(-6, 6, 81)[:, None] * a + offset)
        assert q["distance"].max() < 0.1
        errors.append(float(np.median(q["distance"])))
    assert errors[1] < errors[0]


@pytest.mark.parametrize("dim", [2, 3])
def test_exact_periodic_projection_vs_exhaustive_images(dim):
    rng = np.random.default_rng(704)
    box = np.arange(7.0, 7.0 + dim)
    p = rng.random((60, dim)) * box
    x = rng.random((100, dim)) * box
    graph = filament_graph(p, np.arange(len(p)).reshape(-1, 2), boxsize=SimArray(1000 * box, "pc"))
    a = p[::2]
    v = p[1::2] - a
    v -= np.rint(v / box) * box
    expected = np.full(len(x), np.inf)
    for shift in product((-1, 0, 1), repeat=dim):
        delta = x[:, None, :] - a[None, :, :] - box * np.array(shift)
        f = np.clip((v * delta).sum(-1) / (v * v).sum(-1), 0, 1)
        expected = np.minimum(expected, np.linalg.norm(delta - f[..., None] * v, axis=-1).min(axis=-1))
    got = filament_distance(graph, x)
    np.testing.assert_allclose(got["distance"], expected, atol=2e-14)
    np.testing.assert_allclose(got["offset"] + got["closest"], x, atol=2e-14)


@pytest.mark.parametrize("dim", [2, 3])
def test_half_cell_tube_yields_one_track_and_scale_quality_flag(dim):
    x = np.indices((18,) * dim)
    a = 1000 - np.sum((x[1:] - 8.5) ** 2, axis=0)
    g = filament_skeleton(_grid(a), 990, method="ridge", scales=0.75)
    assert g["length"].shape == (1,)
    np.testing.assert_allclose(g["vertices"][:, 1:], 8.5, atol=1e-9)
    assert g["undersampled"].all()
    assert not g["thick"].any()


def test_filled_periodic_box_and_unresolved_surfaces():
    data = np.ones((7, 7, 7))
    grid = {**_grid(data), "periodic": True}
    with pytest.raises(ValueError, match="exterior"):
        filament_skeleton(grid, 1)
    data[:, :, 1:] = 0
    g = filament_skeleton(grid, 1)
    assert g["thick"].all() and g["thick"].size == 49
    assert not g["undersampled"].any()


def test_projection_tolerance_is_local_even_with_a_remote_long_segment():
    g = filament_graph([[0, 1e-4], [1, 1e-4], [0, 0], [1, 0], [0, 1e12], [1e12, 1e12]], [[0, 1], [2, 3], [4, 5]])
    q = filament_distance(g, [0.3, 0])
    assert q["branch"] == 1 and not q["tie"] and q["distance"] < 1e-15


def _voxel_euler(mask):
    """Count closed voxel vertices, edges, faces and cubes independently of the graph."""
    chi = 0
    for extent in product((0, 1), repeat=mask.ndim):
        used = np.zeros(tuple(n + 1 - w for n, w in zip(mask.shape, extent, strict=True)), bool)
        for shift in product(*(range(2 - w) for w in extent)):
            used[tuple(slice(a, a + n) for a, n in zip(shift, mask.shape, strict=True))] |= mask
        chi += int(used.sum()) * (-1) ** sum(extent)
    return chi


@pytest.mark.parametrize("dim", [2, 3])
def test_geometric_components_and_cycles_match_mask_invariants(dim):
    rng = np.random.default_rng(530)
    masks = [rng.random((7,) * dim) < fraction for fraction in (0.1, 0.35, 0.55, 0.8, 0.95)]
    if dim == 3:
        x, y, z = np.indices((19,) * 3) - 9
        r2 = x * x + y * y + z * z
        masks.extend((np.hypot(np.hypot(x, y) - 5, z) <= 2, (r2 <= 49) & (r2 > 16)))
    for mask in masks:
        components = label(mask, np.ones((3,) * dim))[1]
        # Padding joins all exterior background cells, leaving only enclosed cavities.
        cavities = label(~np.pad(mask, 1))[1] - 1 if dim == 3 else 0
        cycles = components + cavities - _voxel_euler(mask)
        g = filament_skeleton(_grid(mask), 0.5)
        assert len(np.unique(g["component"])) == components
        assert len(g["links"]) - len(g["vertices"]) + components == cycles


@pytest.mark.parametrize("separation,expected", [(2.0, [0.0]), (3.0, [-1.251, 1.251])])
@pytest.mark.parametrize("phase", [0.0, 0.2])
def test_parallel_gaussians_straddling_a_grid_face_have_resolved_unique_axes(separation, expected, phase):
    # After smoothing the transverse dispersion is 1.25. Two equal Gaussians
    # switch from one to two maxima at separation 2 * 1.25. At separation 3
    # the nonzero peak solves x = 1.5 tanh(1.5 x / 1.25^2).
    e = np.linspace(-10, 10, 65)
    c = (e[1:] + e[:-1]) / 2
    shift = phase * (e[1] - e[0])
    x = c - shift
    peaks = np.exp(-0.5 * (x - separation / 2) ** 2) + np.exp(-0.5 * (x + separation / 2) ** 2)
    field = peaks[:, None] * np.exp(-0.5 * c**2)
    grid = {
        "axes": tuple("xyz"),
        "edges": (e, e, np.linspace(-4, 4, 17)),
        "density": np.repeat(field[..., None], 16, axis=-1),
    }
    g = filament_skeleton(grid, 0.15, method="ridge", scales=0.75)
    assert len(g["length"]) == len(expected)
    assert np.count_nonzero(g["degree"] == 1) == 2 * len(expected)
    np.testing.assert_allclose(g["length"], 7.5)
    np.testing.assert_allclose(g["vertices"][:, 1], 0, atol=2e-12)
    np.testing.assert_allclose(np.sort(g["vertices"][g["ends"][:, 0], 0]) - shift, expected, atol=0.03)


@pytest.mark.parametrize("axis", [(1, 1, 0), (1, 0.4, 0), (1, 0.03, 0.002)])
def test_almost_face_aligned_ridge_does_not_split_at_a_subcell_offset(axis):
    from pynbodyext.properties import filament_frame

    e = np.linspace(-6, 6, 25)
    c = (e[1:] + e[:-1]) / 2
    u = np.asarray(axis, dtype=float)
    u /= np.linalg.norm(u)
    offset = np.array([0, 0.05, 0.00005])
    x = np.stack(np.meshgrid(c, c, c, indexing="ij"), axis=-1) - offset
    r2 = np.sum(x**2, axis=-1) - (x @ u) ** 2
    grid = {"axes": tuple("xyz"), "edges": (e,) * 3, "density": np.exp(-r2 / 2)}
    g = filament_skeleton(
        grid, 0.2, method="ridge", scales=0.75, min_response=0.08, max_tangent_ratio=0.5, min_length=1.25
    )
    q = filament_distance(g, np.linspace(-3, 3, 51)[:, None] * u + offset)
    assert q["distance"].max() < 0.01
    f = filament_frame(g, branch=int(q["branch"][25]))
    assert f["refined"].all()
    np.testing.assert_array_equal(f["refined"], g["refined"][f["vertex"]])


@pytest.mark.parametrize("dim", [2, 3])
def test_tensor_derivatives_recover_mixed_terms_in_physical_coordinates(dim):
    from pynbodyext.kernels._filament_detection import _tensor_derivatives

    step = np.array([0.23, 1.7, 0.7])[:dim]
    stencil = np.array(list(product((-1, 0, 1), repeat=dim))) * step
    x = np.random.default_rng(208).uniform(-1.0, 1.0, size=(9, dim)) * step
    # A product of independent quadratics contains the highest mixed terms as well.
    p = np.prod(3 + stencil - 0.4 * stencil**2, axis=1)
    grad, hess = _tensor_derivatives(np.tile(p, (len(x), 1)), x, step)
    y = 3 + x - 0.4 * x**2
    for i in range(dim):
        a = np.delete(y, i, axis=1).prod(axis=1)
        np.testing.assert_allclose(grad[:, i], a * (1 - 0.8 * x[:, i]), atol=1e-12)
        np.testing.assert_allclose(hess[:, i, i], -0.8 * a, atol=1e-12)
        for j in range(dim):
            if i != j:
                b = np.delete(y, [i, j], axis=1).prod(axis=1)
                np.testing.assert_allclose(hess[:, i, j], b * (1 - 0.8 * x[:, i]) * (1 - 0.8 * x[:, j]), atol=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
def test_unsupported_derivative_stencil_cannot_make_a_constant_strip_look_like_a_ridge(dim):
    narrow = np.full((9,) * dim, np.nan)
    narrow[(slice(None),) + (4,) * (dim - 1)] = 1
    # At sigma = 0.1 cell the truncated filter does not reach any neighbours.
    # The bright strip has no transverse observations for estimating curvature.
    g = filament_skeleton(_grid(narrow), 0.5, method="ridge", scales=0.1)
    assert not len(g["vertices"])
    measured = filament_skeleton(_grid(np.nan_to_num(narrow)), 0.5, method="ridge", scales=0.1)
    np.testing.assert_allclose(measured["length"], [8])
    assert measured["undersampled"].all()


def test_local_refinement_keeps_taylor_fallback_for_unresolved_maxima():
    from pynbodyext.kernels._filament_detection import _refine

    x, y = np.indices((7, 7), dtype=float) - 3
    direction = np.broadcast_to([[1.0], [0.0]], (3, 2, 1))
    seed = np.array([[0.25, 0.0], [1.1, 0.0], [-0.1, 0.0]])
    # Central stencil has a maximum. A neighbouring stencil on the far right
    # has positive curvature in the normal direction.
    data = -((x - 0.125) ** 2) + 0.5 * y
    data[-1] = 10.0
    delta, flag = _refine(data, np.array([[2, 2], [2, 2], [4, 2]]), np.ones(2), direction, seed.copy(), np.zeros(3))
    np.testing.assert_array_equal(flag, [True, False, False])
    np.testing.assert_allclose(delta[0], [0.125, 0])
    np.testing.assert_array_equal(delta[1:], seed[1:])
