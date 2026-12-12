"""Exact membership is independent of sequence order, multiplicity and view labels."""

from dataclasses import FrozenInstanceError

import pytest

from pynbodyext.core.calculate.interfaces import SavedInput
from pynbodyext.core.calculate.runtime.persistence import particle_overlap
from pynbodyext.core.calculate.runtime.sim_identity import particle_index_digest


def view(indices=None, *, count=5, root=("sim", "snapshot")):
    signature = root if indices is None else root + ("subset", particle_index_digest(indices))
    return SavedInput(signature, root, None, count, indices)


def test_overlap_counts_distinct_particles_in_each_direction():
    left, right = view((3, 1, 1, 2)), view((4, 1, 4))
    result = particle_overlap(left, right)
    assert (result.left_count, result.right_count, result.intersection_count) == (3, 2, 1)
    assert (result.left_fraction, result.right_fraction) == (1 / 3, 1 / 2)
    assert not result.is_subset and not result.is_superset and not result.same_sequence
    reverse = particle_overlap(right, left)
    assert (reverse.left_fraction, reverse.right_fraction) == (1 / 2, 1 / 3)
    assert reverse.intersection_count == 1
    with pytest.raises(FrozenInstanceError):
        result.intersection_count = 2


def test_equal_sets_may_differ_in_order_or_multiplicity():
    left = view((1, 0, 1))
    for indices in ((1, 0), (1, 1, 0), (1, 0, 1)):
        result = particle_overlap(left, view(indices))
        assert result.is_subset and result.is_superset
        assert result.left_fraction == result.right_fraction == 1.0
        assert result.same_sequence == (left.indices == indices)
    assert particle_overlap(view(), view(tuple(range(5)))).same_sequence
    assert not particle_overlap(view(), view((4, 3, 2, 1, 0))).same_sequence


def test_empty_and_disjoint_are_distinct():
    relation = particle_overlap(view(()), view((0,)))
    assert relation.left_fraction is None and relation.right_fraction == 0
    assert relation.is_subset and not relation.is_superset
    both = particle_overlap(view(count=0), view((), count=0))
    assert both.is_subset and both.is_superset and both.same_sequence
    assert both.left_fraction is both.right_fraction is None
    disjoint = particle_overlap(view((1,)), view((0,)))
    assert disjoint.left_fraction == disjoint.right_fraction == 0
    assert not disjoint.is_subset and not disjoint.is_superset


def test_root_uses_count_without_materializing_its_indices():
    count = 10**12
    root, child = view(count=count), view((1, 1, count - 1), count=count)
    assert particle_overlap(root, root).same_sequence
    result = particle_overlap(root, child)
    assert result.left_count == count and result.right_count == result.intersection_count == 2
    assert result.is_superset and not result.is_subset
    assert particle_overlap(child, root).is_subset


def test_incompatible_index_spaces_are_rejected():
    base = view(root=("sim", "s", 1))
    for incompatible in (True, 1.0, "1", 2):
        with pytest.raises(ValueError, match="root"):
            particle_overlap(base, view(root=("sim", "s", incompatible)))
    with pytest.raises(ValueError, match="count"):
        particle_overlap(view(), view(count=4))


@pytest.mark.parametrize("indices", [(-1,), (5,), (False,), (1.0,)])
def test_invalid_indices_cannot_claim_root_containment(indices):
    with pytest.raises(ValueError, match="indices"):
        particle_overlap(view(), view(indices))
