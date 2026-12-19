"""Sparse catalogue coincidences, ties and externally supplied evidence."""

import numpy as np
import pytest

from pynbodyext.properties.crossmatch import crossmatch_catalogues, external_matches


def test_overlap_with_ties_bidirectional_best_missing_and_uint64():
    top = 2**64 - 1
    left = {"sun": [top, 1, 3, 5, 6], "moon": [4, top - 1], "none": [], "dark": [88]}
    right = {top: [1, 4, top, top - 1], 1: [5, 6, 90], 2: [100]}
    result = crossmatch_catalogues(left, right)
    assert result.unmatched_left == ("none", "dark")
    assert result.unmatched_right == (2,)
    assert [(p.left, p.right, p.shared) for p in result.pairs] == [("sun", top, 2), ("sun", 1, 2), ("moon", top, 2)]
    p, q, r = result.pairs
    assert p.left_fraction == 2 / 5 and p.right_fraction == 1 / 2
    assert p.left_best and p.right_best and p.mutual_best and p.left_tied and p.right_tied
    assert q.left_tied and not q.right_tied
    assert not r.left_tied and r.right_tied


def test_random_sparse_counts_against_sets():
    rng = np.random.default_rng(571)
    ids = np.arange(2000, dtype=np.uint64) + np.uint64(2**63)
    a = dict(enumerate(np.array_split(rng.permutation(ids)[:1600], 31)))
    b = dict(enumerate(np.array_split(rng.permutation(ids)[:1100], 35)))
    result = crossmatch_catalogues(a, b)
    counts = {(i, j): len(set(x) & set(y)) for i, x in a.items() for j, y in b.items()}
    assert {(p.left, p.right): p.shared for p in result.pairs} == {k: v for k, v in counts.items() if v}
    for p in result.pairs:
        row = [counts[p.left, j] for j in b]
        col = [counts[i, p.right] for i in a]
        assert p.left_best == (p.shared == max(row))
        assert p.right_best == (p.shared == max(col))
        assert p.mutual_best == (p.left_best and p.right_best)
        assert p.left_tied == (p.left_best and row.count(p.shared) > 1)
        assert p.right_tied == (p.right_best and col.count(p.shared) > 1)


def test_no_overlap_no_candidate():
    empty = crossmatch_catalogues({"x": [], "y": [4]}, {})
    assert empty.pairs == () and empty.unmatched_left == ("x", "y")
    assert crossmatch_catalogues({"a": [1]}, {"b": [2]}).pairs == ()


@pytest.mark.parametrize("bad", [{"a": [1.0]}, {"a": [True]}, {"a": [3], "b": [3]}, {"a": [1, 1]}, {"a": [-1]}])
def test_invalid_ids_and_ambiguous_membership(bad):
    for left, right in ((bad, {}), ({}, bad)):
        with pytest.raises(ValueError):
            crossmatch_catalogues(left, right)


def test_external_links_preserve_version_and_no_invented_coverage():
    links = [(1, "a"), (1, "b"), (2, "b")]
    result = external_matches(
        iter(links), left_ids=[1, 2, 3], right_ids=["a", "b", "c"], source="run-A to B", version="v4"
    )
    assert [(p.left, p.right) for p in result.pairs] == links
    assert all(p.shared is None and p.left_fraction is None and p.mutual_best is None for p in result.pairs)
    assert (result.source, result.version) == ("run-A to B", "v4")
    assert result.unmatched_left == (3,) and result.unmatched_right == ("c",)


@pytest.mark.parametrize(
    "changes",
    [{"pairs": [(1, 1)]}, {"pairs": [(1, 2), (1, 2)]}, {"version": ""}, {"source": " "}, {"left_ids": [1, 1]}],
)
def test_external_links_validate_provenance_and_domains(changes):
    options = {"pairs": [(1, 2)], "left_ids": [1], "right_ids": [2], "source": "a", "version": "1"}
    with pytest.raises(ValueError):
        external_matches(**(options | changes))


def test_gadget_fof_and_condensed_subhalo_overlaps(subfind):
    cat = subfind.halos()
    cat.load_all()
    subfind.halos(subhalos=True).load_all()
    ids = {i: cat[i].dm["iord"] for i in range(16)}
    children = {(i, j): cat[i].subhalos[j].dm["iord"] for i in ids for j in range(len(cat[i].subhalos))}
    result = crossmatch_catalogues(ids, children)
    for pair in result.pairs:
        assert pair.left == pair.right[0]
        assert pair.shared == len(children[pair.right])
        assert pair.right_fraction == 1
    assert sum(p.shared for p in result.pairs) == sum(map(len, children.values()))
