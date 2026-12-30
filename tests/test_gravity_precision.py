"""Reference precision under cancellation, permutation and true singularities."""

from itertools import permutations

import numpy as np
import pytest
from native_helpers import require_native

require_native()

from pynbodyext.gravity import Gravity, KernelKind

ALL = ("potential", "acceleration", "tidal")


def test_large_accelerations_leave_a_resolvable_unit_in_every_source_order():
    x = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    m = np.array([2.0**55, 4.0, 2.0**55])
    q = np.zeros((1, 3))
    for order in permutations(range(3)):
        g = Gravity(x[list(order)], m[list(order)])
        result = g.solve(q, method="direct", summation="compensated", quantities="acceleration")
        np.testing.assert_array_equal(result.acceleration, [[1.0, 0.0, 0.0]])
        assert result.potential is None and result.tidal is None


@pytest.mark.parametrize("shift", [0.0, 0.5])
def test_reciprocal_pairs_preserve_a_small_force_between_massive_reflections(shift):
    # The tiny force is far below one ulp of the two large direct terms.
    # Opposite binary displacements are exact in either chart.
    p = np.full((1, 3), shift)
    x = p + np.array([[2.0**-14, 0.0, 0.0], [0.1, 0.0, 0.0], [-(2.0**-14), 0.0, 0.0]])
    m = np.array([2.0**36, 1.0, 2.0**36])
    ref = Gravity(x[1:2], m[1:2]).solve(p, method="ewald", box_size=1.0, threads=1)
    for order in permutations(range(3)):
        g = Gravity(x[list(order)], m[list(order)])
        a = g.solve(p, method="ewald", box_size=1.0, threads=2, summation="compensated")
        assert a.diagnostics["reciprocal"] == "pair_displacements"
        np.testing.assert_allclose(a.acceleration, ref.acceleration, rtol=2e-13, atol=2e-12)


@pytest.mark.parametrize("law", list(KernelKind))
@pytest.mark.parametrize("method", ["direct", "ewald"])
def test_checked_reference_matches_fast_path_for_ordinary_mixed_targets(law, method):
    rng = np.random.default_rng(54281)
    x = rng.uniform(-0.4, 1.7, (14, 3))
    h = None if law == KernelKind.No else np.resize([0.0, 0.02, 0.07], len(x))
    g = Gravity(x, rng.uniform(0.1, 1.0, len(x)), h, law)
    q = np.vstack([x[:5], rng.random((3, 3))])
    rows = np.array([0, 1, 2, 3, 4, -1, -1, -1])
    lengths = None if h is None else np.linspace(0.0, 0.15, len(q))
    settings = {"method": method, "box_size": 1.0, "threads": 2}
    options = {"quantities": ALL, "source_indices": rows, "target_softening": lengths}
    reference = g.solve(q, **settings, **options)
    field = g.prepare(summation="compensated", block_size=3, **settings)
    actual = field.evaluate(q, **options)
    assert actual.diagnostics["summation"] == "compensated"
    for name in ALL:
        np.testing.assert_allclose(getattr(actual, name), getattr(reference, name), atol=2.0e-11, rtol=2.0e-12)
    ref_self = g.solve(**settings, quantities=ALL)
    self_sum = field.evaluate(quantities=ALL)
    for name in ALL:
        np.testing.assert_allclose(getattr(self_sum, name), getattr(ref_self, name), atol=2.0e-11, rtol=2.0e-12)


def test_reference_keeps_singular_pair_and_zero_mass_distinct():
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    for method, box in [("direct", None), ("ewald", 3.0)]:
        g = Gravity(x, [0.0, 2.0])
        r = g.solve(x, method=method, box_size=box, summation="compensated", quantities=ALL)
        assert np.isfinite(r.acceleration[0]).all()
        assert np.isneginf(r.potential[1])
        assert np.isnan(r.acceleration[1]).all()
    for method in ("tree", "fmm", "tree_ewald", "pm", "p3m"):
        with pytest.raises(ValueError, match="summation"):
            g.prepare(method, box_size=None if method in ("tree", "fmm") else 3.0, summation="compensated")
    with pytest.raises(ValueError, match="summation"):
        g.prepare("direct", summation=True)


@pytest.mark.parametrize("method", ["direct", "ewald", "tree_ewald", "fmm_ewald", "p3m", "treepm", "fmmpm"])
def test_opposite_faces_preserve_separations_smaller_than_one_box_ulp(method):
    from math import fsum

    eps, hi = 2e-17, np.nextafter(1.0, 0.0)
    s = np.array([[eps, 0.1, 0.1], [hi, 0.4, 0.4], [np.nextafter(0.5, 0.0), 0.8, 0.8]])
    q = np.array([[1.0, 0.1, 0.1], [hi, 0.1, 0.1], [eps, 0.4, 0.4], [-1.2e-16, 0.4, 0.4], [-0.5, 0.8, 0.8]])
    # Subtracting both positions first would round the displacement to
    # exactly +/- one box for some of these distinct, finite pairs.
    dx = np.array(
        [fsum((row[0], -s[i, 0], turn)) for row, i, turn in zip(q, [0, 0, 1, 1, 2], [-1, -1, 1, 1, 1], strict=True)]
    )
    assert np.all(dx != 0.0)
    opts = {"mesh": 32} if method in ("p3m", "treepm", "fmmpm") else {}
    out = Gravity(s, np.ones(len(s))).solve(
        q, method=method, box_size=1.0, theta=0, threads=1, quantities=("potential", "acceleration", "tidal"), **opts
    )
    # All regular image fields and other sources are negligible on this scale.
    np.testing.assert_allclose(out.potential, -1.0 / np.abs(dx), rtol=4e-14)
    np.testing.assert_allclose(out.acceleration[:, 0], -dx / np.abs(dx) ** 3, rtol=4e-14)
    np.testing.assert_allclose(out.tidal[:, 0, 0], 2.0 / np.abs(dx) ** 3, rtol=4e-14)


@pytest.mark.parametrize("method", ["tree_ewald", "fmm_ewald"])
def test_left_probe_includes_the_second_negative_image_inside_spline_support(method):
    # Moving -0.45 into the positive source chart would round the input.
    # Keep the probe signed. The source at 0.99 - 2 is then 0.56 away.
    g = Gravity([[0.99, 0.0, 0.0]], [1.0], 0.85, KernelKind.Spline)
    x = [[-0.45, 0.0, 0.0]]
    opts = {"box_size": 1.0, "split_scale": 0.05, "theta": 0, "quantities": ("potential", "acceleration", "tidal")}
    actual = g.solve(x, method=method, **opts)
    ref = g.solve(x, method="ewald", **opts)
    for name in opts["quantities"]:
        np.testing.assert_allclose(getattr(actual, name), getattr(ref, name), atol=5e-13)


def test_nearest_image_keeps_half_box_ties_and_distinct_multi_period_probes():
    g = Gravity([[0.0, 0.0, 0.0]], [1.0])
    p = np.zeros((4, 3))
    p[:, 0] = [-1.5, -0.5, 0.5, 1.5]
    np.testing.assert_array_equal(g.direct_accelerations(p, box_size=1.0)[:, 0], [-4.0, -4.0, 4.0, 4.0])
    g = Gravity([[2.0e-17, 0.0, 0.0]], [1.0])
    p[:, 0] = [-5.0, -2.0, 2.0, 5.0]
    np.testing.assert_allclose(g.direct_potentials(p, box_size=1.0), -5e16, rtol=2e-15)


@pytest.mark.parametrize("x, q, box", [(2.0e-17, 1.0, 1.0), (np.nextafter(1.0, 0.0), -1.2e-16, 1.0), (0.0, 1.0, 0.1)])
def test_compensated_phase_resolves_weak_softened_force_across_a_seam(x, q, box):
    from math import remainder

    dx = remainder(q, box) - remainder(x, box)
    g = Gravity([[x, 0, 0]], [1], 0.04 * box, KernelKind.Plummer)
    out = g.solve([[q, 0, 0]], method="ewald", box_size=box, summation="compensated", quantities=ALL)
    # The force vanishes at coincidence. The finite first-order change
    # must include the reciprocal field as well as the screened pairs.
    np.testing.assert_allclose(out.acceleration[0, 0], dx * out.tidal[0, 0, 0], rtol=3e-10, atol=0.0)


@pytest.mark.parametrize("origin", [-1.0e-17, 1.0e-17])
def test_a_rounded_half_period_is_not_an_exact_nearest_image_tie(origin):
    g = Gravity([[origin, 0.0, 0.0]], [1.0])
    p = np.zeros((4, 3))
    p[:, 0] = [-1.5, -0.5, 0.5, 1.5]
    expected = -4.0 * np.sign(origin)
    np.testing.assert_array_equal(g.direct_accelerations(p, box_size=1.0)[:, 0], expected)
    field = g.solve(p, method="direct", box_size=1.0, quantities=ALL)
    np.testing.assert_array_equal(field.acceleration[:, 0], expected)
    np.testing.assert_array_equal(field.potential, -2.0)
    np.testing.assert_array_equal(field.tidal[:, 0, 0], 16.0)
    # Reversing the very same pair must reverse the acceleration.
    sources = Gravity(p, np.ones(4))
    reverse = sources.solve(g.pos, method="direct", box_size=1.0)
    np.testing.assert_array_equal(reverse.acceleration[:, 0], -4 * expected)
