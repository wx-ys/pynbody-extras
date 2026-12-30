"""A single split Green function for direct neighbours and hierarchical solvers."""

import numpy as np
import pytest
from native_helpers import require_native

require_native()

from pynbodyext import _native
from pynbodyext.gravity import Gravity, KernelKind

ALL = ("potential", "acceleration", "tidal")


def _screened(x, m, h, law, q, rows, lengths, box, threads, tidal, alpha, cutoff):
    """Apply the same inputs as the unsmoothed-cutoff Ewald reference."""
    cells = _native.GravityCells(x, m, h, law, box, alpha, cutoff)
    return cells.evaluate(q, rows, lengths, threads, tidal)


def _sample(n, law):
    rng = np.random.default_rng(73)
    x = rng.random((n, 3))
    x[:3] = [[0.01, 0.42, 0.37], [0.97, 0.41, 0.4], [0.89, 0.44, 0.34]]
    m = rng.lognormal(0, 1, len(x))
    m /= m.sum()
    h = None
    if law == KernelKind.Spline:
        h = rng.uniform(0.04, 0.08, len(x))
    elif law == KernelKind.Plummer:
        h = 0.025
    return Gravity(x, m, h, law)


@pytest.mark.parametrize("law", list(KernelKind))
def test_split_against_independent_periodic_sum(law):
    g = _sample(185, law)
    ref = g.solve(method="ewald", box_size=1, quantities=ALL)
    field = g.prepare("p3m", box_size=1, mesh=48, assignment="pcs", interlace=True, threads=2)
    result = field.evaluate(quantities=ALL)
    for name, limit in zip(ALL, [2.0e-4, 3.0e-4, 5.0e-4], strict=True):
        delta = getattr(result, name) - getattr(ref, name)
        assert np.linalg.norm(delta) / np.linalg.norm(getattr(ref, name)) < limit
    np.testing.assert_allclose(g.mass @ result.acceleration, 0, atol=2e-12)
    rows = np.array([0, 7, 10, 0, 4])
    h = None if g.softening is None else g.softening[rows]
    subset = field.evaluate(g.pos[rows], source_indices=rows, target_softening=h)
    np.testing.assert_allclose(subset.potential, result.potential[rows], atol=3e-14)
    np.testing.assert_allclose(subset.acceleration, result.acceleration[rows], atol=2e-12)


@pytest.mark.parametrize("cut", [0.49, 0.31, 0.24, 0.11])
def test_neighbour_cells_cover_each_pair_once_including_wrapped_seams(cut):
    g = _sample(163, KernelKind.Spline)
    xyz = g.pos - np.array([1.05, -0.25, 2.99])
    targets = np.concatenate([xyz[:3], xyz[3:10] + [1, 0, -1]])
    skip = np.r_[np.arange(3), np.full(7, -1)].astype(np.int64)
    h = g.softening[:10]
    # Compare an identical, untapered inner sphere by choosing a narrow
    # split. The omitted annulus lies at more than 9 screening lengths.
    args = (xyz, g.mass, g.softening, 1, targets, skip, h, 1.0, 2, True, 10 / cut, cut)
    ref = _native.particle_field(*args)
    actual = _screened(*args)
    for a, b in zip(actual, ref, strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-12, atol=1e-11)


def test_short_kernel_matches_potential_and_curvature_through_taper():
    src = np.array([[0.0, 0.0, 0.0]])
    cut = 0.3
    cells = _native.GravityCells(src, None, None, None, 1.0, 10.0, cut)

    def short(x):
        p = np.zeros((len(x), 3))
        p[:, 0] = x
        return cells.evaluate(p, None, None, 1, True)

    x = np.array([0.26, 0.27, 0.29, 0.299, 0.3, 0.301])
    eps = 2.0e-7
    phi, a, t = short(x)
    left, right = short(x - eps), short(x + eps)
    np.testing.assert_allclose((left[0] - right[0]) / (2 * eps), a[:, 0], atol=3.0e-9)
    np.testing.assert_allclose((right[1][:, 0] - left[1][:, 0]) / (2 * eps), t[:, 0, 0], atol=4.0e-5)
    assert np.all(phi[-2:] == 0) and np.all(a[-2:] == 0) and np.all(t[-2:] == 0)


def test_split_does_not_double_count_images_or_singular_self():
    g = Gravity([[0.873, 0.5, 0.17]], [2.0])
    ref = g.solve(method="ewald", box_size=1, quantities=ALL)
    for rs in (0.02, 0.033, 0.04):
        result = g.solve(method="p3m", box_size=1, split_scale=rs, mesh=40, quantities=ALL)
        for key in ALL:
            np.testing.assert_allclose(getattr(result, key), getattr(ref, key), atol=2.0e-8, rtol=0.0)


def test_split_options_reject_unresolved_or_mismatched_physics():
    for options in (
        {"cutoff": 0.51},
        {"split_scale": 0.001},
        {"cutoff": 0.2, "tolerance": 0.01},
        {"poisson": "discrete"},
        {"gradient": "centered"},
        {"cutoff": 0.07},
    ):
        with pytest.raises(ValueError):
            _sample(50, KernelKind.Spline).prepare("p3m", box_size=1, **options)
    g = _sample(10, KernelKind.Spline)
    with pytest.raises(ValueError, match="uniform Plummer"):
        Gravity(g.pos, g.mass, g.softening, KernelKind.Plummer).prepare("p3m", box_size=1)
    with pytest.raises(ValueError, match="target_softening"):
        g.solve(g.pos[:1], method="p3m", box_size=1, target_softening=[0.45])


@pytest.mark.parametrize("kind", [None, 0, 1])
def test_tabulated_complement_matches_analytic_lattice_near_every_interval_edge(kind):
    # Scan both sides of every nearest-polynomial boundary and across
    # t = 6 where the exact erfc code resumes. Stay inside the taper.
    edges = (np.arange(384) + 0.5) / 64
    t = np.r_[edges, 6.0, 6.5]
    t = np.concatenate((np.nextafter(t, 0.0), t, np.nextafter(t, np.inf)))
    q = np.zeros((len(t), 3))
    q[:, 0] = t / 5
    src = np.zeros((1, 3))
    h = np.array([0.037]) if kind is not None else None
    args = (src, np.ones(1), h, kind, q, None, None, 4.0, 2, True, 5.0, 1.6)
    ref = _native.particle_field(*args)
    fast = _screened(*args)
    for actual, exact in zip(fast, ref, strict=True):
        np.testing.assert_allclose(actual, exact, atol=2e-15, rtol=8e-14)


def test_wrapped_cell_distances_keep_close_coordinates_and_half_box_cut():
    # Reduction alone maps the first two coordinates to the same floating
    # point at one box. The unwrapped separation remains representable.
    src = np.array([[-1.0e-18, 0.0, 0.0], [-2.0e-18, 0.0, 0.0], [0.5, 0.0, 0.0]])
    q = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
    h = np.array([1.0e-19, 1.0e-19, 0.0])
    args = (src, np.ones(3), h, 0, q, None, None, 1.0, 1, True, 32.0, 0.5)
    exact = _native.particle_field(*args)
    for actual, reference in zip(_screened(*args), exact, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=5e-14, atol=1e-15)


@pytest.mark.parametrize("cut", [0.5, 0.49, 0.34, 0.19])
def test_second_neighbour_layer_at_corners_and_cell_faces(cut):
    g = _sample(8192, KernelKind.Spline)
    cells = _native.GravityCells(g.pos, g.mass, g.softening, 1, 1.0, 10 / cut, cut)
    assert cells.cells_per_axis * cut > 1
    dx = 1.0 / cells.cells_per_axis
    q = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2 * dx, dx, dx], [dx / 2, 1 - dx, 0.01]])
    args = (g.pos, g.mass, g.softening, 1, q, None, None, 1.0, 2, True, 10 / cut, cut)
    exact = _native.particle_field(*args)
    for actual, reference in zip(cells.evaluate(q, None, None, 2, True), exact, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=3e-12, atol=2e-11)


@pytest.mark.parametrize("offset", [[1.0, -2.0, 3.0], [0.37, -0.89, 0.0], [-0.57, 0.19, 0.42]])
@pytest.mark.parametrize("n", [5, 1024])
def test_translated_cell_charts_preserve_near_pairs_and_external_images(offset, n):
    rng = np.random.default_rng(14039)
    x = np.asarray(offset) + 0.32 * rng.uniform(-1, 1, (n, 3))
    mass = rng.lognormal(size=n)
    h = rng.uniform(0.004, 0.03, n)
    q = x[: min(n, 48)] + [0.003, 0.006, -0.001]
    # Include targets in the indexed chart and in remote copies. A
    # second chart contains a suffix shifted independently of the rest.
    both = np.vstack((q, q + [-3, 1, 2]))
    for mixed in [False, True]:
        src = x.copy()
        if mixed:
            src[2::4] += [1.0, 1.0, -2.0]
        for cut in (0.19, 0.5):
            args = (src, mass, h, 1, both, None, None, 1.0, 2, True, 10 / cut, cut)
            ref = _native.particle_field(*args)
            got = _screened(*args)
            for a, b in zip(got, ref, strict=True):
                np.testing.assert_allclose(a, b, rtol=2e-11, atol=2e-9)


@pytest.mark.parametrize("periods", [1, 3])
@pytest.mark.parametrize("broadcast", [False, True])
def test_fixed_cells_own_source_columns_and_restore_original_particle_order(periods, broadcast):
    rng = np.random.default_rng(42)
    n = 1031
    x = rng.uniform(0.0, periods, (n, 6)).astype("f4")[::-1, ::2]
    m = rng.lognormal(size=n).astype("f4")[::-1]
    length = rng.uniform(0.02, 0.03, n)
    h = np.broadcast_to(length[:1], (n,)) if broadcast else length[::-1]
    q, ht = x.copy(), h.copy()
    rows = np.arange(n, dtype=np.int64)
    cells = _native.GravityCells(x, m, h, 1, 1.0, 36.0, 0.3)
    expected = _native.particle_field(x, m, h, 1, q, rows, ht, 1.0, 1, True, 36.0, 0.3)
    before = cells.evaluate(q, rows, ht, 1, True)
    x[:] = np.nan
    m[:] = -1
    length[:] = np.inf
    after = cells.evaluate(q, rows, ht, 3, True)
    ix = rng.permutation(n)
    shuffled = cells.evaluate(q[ix], rows[ix], ht[ix], 2, True)
    for value, old, reindexed, ref in zip(after, before, shuffled, expected, strict=True):
        np.testing.assert_array_equal(value, old)
        np.testing.assert_array_equal(value[ix], reindexed)
        np.testing.assert_allclose(value, ref, atol=5e-9, rtol=2e-11)
    with pytest.raises(ValueError, match="positions"):
        cells.evaluate(q, rows[ix], ht, 1, False)
    with pytest.raises(ValueError, match="source_indices"):
        cells.evaluate(q, rows + 1, ht, 1, False)
    with pytest.raises(ValueError, match="target_softening"):
        cells.evaluate(q, rows, -ht, 1, False)
    with pytest.raises(ValueError, match="soften"):
        _native.GravityCells(q, None, length, 1, 1.0, 36.0, 0.3)


@pytest.mark.parametrize("sources, probe", [([2.0**51 + 0.5], 0.34375), ([-0.0625, 0.125], 2.0**53)])
def test_cell_culling_preserves_pairs_across_distant_charts(sources, probe):
    # All input phases are exactly representable. The raw separation
    # may lose a fraction of a period before the cell test.
    x = np.zeros((len(sources), 3))
    x[:, 0] = sources
    m = np.ones(len(x))
    q = np.array([[probe, 0.0, 0.0]])
    args = (None, None, 1.0, 1, True, 12.5, 0.35)
    # The reference uses the central, untapered complement.
    ref = _native.particle_field(x % 1, m, None, None, q % 1, *args)
    actual = _screened(x, m, None, None, q, *args)
    assert np.linalg.norm(ref[1]) > 1.0
    for a, b in zip(actual, ref, strict=True):
        np.testing.assert_allclose(a, b, atol=2e-14, rtol=5e-14)
