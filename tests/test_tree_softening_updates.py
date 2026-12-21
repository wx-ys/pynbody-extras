"""Changing a cached octree's softening lengths must also update its opening criterion."""

import numpy as np
import pytest
from native_helpers import require_native

require_native()

from pynbodyext import _native


def test_added_plummer_lengths_match_two_source_solution():
    # Geometrically the root is far enough to approximate. With h = 40 the
    # target lies inside both softened regions, so the tree must visit the leaves.
    positions = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    point = np.array([[0.0, 0.0, 10.0]])
    tree = _native.Octree(positions, leaf_capacity=1, kernel=0)
    tree.set_softenings(np.broadcast_to(40.0, 2))
    r2 = 1.0 + 10.0**2 + 40.0**2
    np.testing.assert_allclose(tree.potentials_at_points(point, 0.7), [-2 / np.sqrt(r2)], rtol=1e-14)
    np.testing.assert_allclose(tree.accelerations_at_points(point, 0.7), [[0, 0, -20 / r2**1.5]], rtol=1e-14)


@pytest.mark.parametrize("kernel", [0, 1], ids=["plummer", "spline"])
@pytest.mark.parametrize("order", [0, 3])
@pytest.mark.parametrize("before, after", [(None, 120), (0.01, 120), (120, 0.01), (120, None)])
def test_updated_tree_matches_reconstruction(before, after, order, kernel):
    # The isolated third source can accept the first two as one node until
    # one member's softening becomes large. Test both it and an external target.
    pos = np.array([[-1.0, 0, 0], [1.0, 0, 0], [30.0, 0, 0]])
    mass = np.array([1.0, 2.0, 3.0])
    points = np.array([[0.0, 0.0, 80.0], [0, 0, 1.0]])

    def lengths(h):
        return None if h is None else np.array([0.25, 0.125, h], dtype=np.float32)[::-1]

    tree = _native.Octree(pos, mass, 1, order, lengths(before), kernel)
    fresh = _native.Octree(pos, mass, 1, order, lengths(after), kernel)
    update = lengths(after)
    tree.set_softenings(update)
    if update is not None:
        update[:] = 0  # The tree owns its new lengths.
    with pytest.raises(ValueError, match="softenings"):
        tree.set_softenings(np.ones(len(pos) - 1))
    for quantity in ("potentials", "accelerations"):
        for method, args in (("compute_" + quantity, ()), (quantity + "_at_points", (points,))):
            actual = getattr(tree, method)(*args, theta=0.7)
            expected = getattr(fresh, method)(*args, theta=0.7)
            np.testing.assert_array_equal(actual, expected)
