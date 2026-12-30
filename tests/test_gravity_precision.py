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
