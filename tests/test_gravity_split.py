"""A single split Green function for direct neighbours and hierarchical solvers."""

import numpy as np
import pytest
from native_helpers import require_native

require_native()

from pynbodyext import _native
from pynbodyext.gravity import Gravity, KernelKind

ALL = ("potential", "acceleration", "tidal")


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
    actual = _native.GravityCells(xyz, 1.0, cut).evaluate(*args)
    for a, b in zip(actual, ref, strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-12, atol=1e-11)


def test_short_kernel_matches_potential_and_curvature_through_taper():
    src = np.array([[0.0, 0.0, 0.0]])
    cut = 0.3
    cells = _native.GravityCells(src, 1.0, cut)

    def short(x):
        p = np.zeros((len(x), 3))
        p[:, 0] = x
        return cells.evaluate(src, np.ones(1), None, None, p, None, None, 1.0, 1, True, 10.0, cut)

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
        dict(cutoff=0.51),
        dict(split_scale=0.001),
        dict(cutoff=0.2, tolerance=0.01),
        dict(poisson="discrete"),
        dict(gradient="centered"),
        dict(cutoff=0.07),
    ):
        with pytest.raises(ValueError):
            _sample(50, KernelKind.Spline).prepare("p3m", box_size=1, **options)
    g = _sample(10, KernelKind.Spline)
    with pytest.raises(ValueError, match="uniform Plummer"):
        Gravity(g.pos, g.mass, g.softening, KernelKind.Plummer).prepare("p3m", box_size=1)
    with pytest.raises(ValueError, match="target_softening"):
        g.solve(g.pos[:1], method="p3m", box_size=1, target_softening=[0.45])
