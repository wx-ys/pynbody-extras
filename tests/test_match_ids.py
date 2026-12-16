"""Exact paired row indices for particle and tracer ID lookups."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.util import arrays


def test_match_ids_preserves_query_rows_and_repeated_parents():
    particles = SimArray([42, 7, 18], dtype=np.int64)
    parents = np.array([18, 99, 42, 18, 1, 7], dtype=np.int32)
    i, j = arrays.match_ids(particles, parents)
    assert i.dtype == j.dtype == np.intp
    assert i.tolist() == [2, 0, 2, 1]
    assert j.tolist() == [0, 2, 3, 5]
    np.testing.assert_array_equal(particles[i], parents[j])
    np.testing.assert_array_equal(particles, [42, 7, 18])
    np.testing.assert_array_equal(parents, [18, 99, 42, 18, 1, 7])


@pytest.mark.parametrize(("reference", "query"), [([], []), ([1], []), ([], [1]), ([2, 3], [1, 4])])
def test_match_ids_returns_empty_index_arrays_on_miss(reference, query):
    i, j = arrays.match_ids(reference, query)
    assert i.shape == j.shape == (0,)
    assert i.dtype == j.dtype == np.intp


def test_signed_unsigned_matches_are_exact_in_both_directions():
    signed = np.array([-1, 2**53 + 1, 2**63 - 1, 0], dtype=np.int64)
    unsigned = np.array([2**64 - 1, 2**53, 0, 2**63, 2**53 + 1], dtype=np.uint64)
    i, j = arrays.match_ids(signed, unsigned)
    assert (i.tolist(), j.tolist()) == ([3, 1], [2, 4])
    i, j = arrays.match_ids(unsigned, signed)
    assert (i.tolist(), j.tolist()) == ([4, 2], [1, 3])


def test_python_integer_lists_do_not_round_large_unsigned_ids():
    i, j = arrays.match_ids([0, 2**63 + 1], [2**63, 2**63 + 1, 0, 2**63 + 1])
    assert (i.tolist(), j.tolist()) == ([1, 0, 1], [1, 2, 3])


def test_reference_must_be_unique_even_without_queries():
    with pytest.raises(ValueError, match="unique"):
        arrays.match_ids([1, 2, 1], [])


@pytest.mark.parametrize(
    "invalid",
    [
        1,
        [[1]],
        [1.0],
        [False, 2],
        ["1"],
        [np.timedelta64(1, "ns")],
        np.array([True]),
        np.array([], dtype=float),
        np.ma.array([1], mask=[True]),
    ],
)
def test_both_id_inputs_require_one_dimensional_integers(invalid):
    with pytest.raises(ValueError, match="reference"):
        arrays.match_ids(invalid, [1])
    with pytest.raises(ValueError, match="query"):
        arrays.match_ids([1], invalid)
