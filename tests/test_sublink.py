"""SubLink pointers and catalogue coordinates are distinct even for small trees."""

import h5py
import numpy as np
import pytest


def columns():
    # Same SubfindID in two snapshots. The main progenitor skips a snapshot.
    base = 2**53 + 17
    return {
        "SubhaloID": np.array([base + 2, base + 1, base + 3, base], dtype=np.int64),
        "SnapNum": np.array([96, 97, 98, 99]),
        "SubfindID": np.array([7, 8, 2, 7]),
        "DescendantID": np.array([base + 1, base, base, -1]),
        "FirstProgenitorID": np.array([-1, base + 2, -1, base + 1]),
        "NextProgenitorID": np.array([-1, base + 3, -1, -1]),
        "TreeID": np.full(4, 18),
    }


def test_tree_uses_pointers_not_row_order_or_adjacent_snapshot_numbers(tmp_path):
    from pynbodyext.sublink import SubLinkTree

    path = tmp_path / "tree.hdf5"
    with h5py.File(path, "w") as handle:
        handle.update(columns())
    tree = SubLinkTree.read(path)
    root = tree[99, 7]
    assert root.subhalo_id == 2**53 + 17
    assert tree.descendant(root.key) is None
    assert tree.descendant((97, 8)) is root
    assert [p.key for p in tree.main_branch(root.key)] == [(99, 7), (97, 8), (96, 7)]
    assert [p.key for p in tree.progenitors(root.key)] == [(97, 8), (98, 2)]
    assert {p.key for p in tree.ancestors(root.key)} == {(96, 7), (97, 8), (98, 2)}
    assert tree.progenitors((96, 7)) == ()
    assert [node.key for node in tree.mergers(root.key)] == [(99, 7)]
    assert not list(tree.mergers((97, 8)))
    with pytest.raises(ValueError):
        tree[99, 7.0]
    with pytest.raises(KeyError):
        tree[99, root.subhalo_id]


def test_cut_subtree_preserves_external_pointers_and_never_follows_minus_one():
    from pynbodyext.sublink import SubLinkTree

    data = columns()
    tree = SubLinkTree.read(data, root=(97, 8))
    assert len(tree) == 2
    assert [p.key for p in tree.main_branch((97, 8))] == [(97, 8), (96, 7)]
    with pytest.raises(KeyError, match="outside"):
        tree.descendant((97, 8))
    # A main-branch-only download does not prove the absence of other progenitors.
    partial = SubLinkTree.read({k: v[[0, 1, 3]] for k, v in data.items()})
    assert len(partial.main_branch((99, 7))) == 3
    with pytest.raises(KeyError, match="outside"):
        partial.progenitors((99, 7))
    with pytest.raises(KeyError, match="outside"):
        list(partial.mergers((99, 7)))


@pytest.mark.parametrize(
    "field, index, value",
    [
        ("SubhaloID", 1, 2**53 + 17),
        ("SnapNum", 0, 99),
        ("TreeID", 0, 20),
        ("FirstProgenitorID", 3, 2**53 + 19),
        ("DescendantID", 1, -2),
        ("NextProgenitorID", 1, 2**53 + 18),
        ("NextProgenitorID", 2, 2**53 + 18),  # two-node cycle
        ("NextProgenitorID", 1, -1),  # sibling already present but unreachable
    ],
)
def test_invalid_topology_is_rejected(field, index, value):
    from pynbodyext.sublink import SubLinkTree

    data = columns()
    data[field][index] = value
    with pytest.raises(ValueError):
        SubLinkTree.read(data)


def test_minimal_fields_still_preserve_the_main_progenitor():
    from pynbodyext.sublink import SubLinkTree

    data = columns()
    del data["NextProgenitorID"], data["TreeID"]
    tree = SubLinkTree.read(data)
    assert [p.key for p in tree.progenitors((99, 7))] == [(97, 8), (98, 2)]
    assert len(tree.main_branch((99, 7))) == 3


def test_main_branch_mapping_can_retain_original_full_tree_offsets():
    from pynbodyext.sublink import SubLinkTree

    partial = {name: value[[3, 1, 0]] for name, value in columns().items()}
    base = int(partial["SubhaloID"][0])
    partial["LastProgenitorID"] = [base + 3, base + 2, base + 2]
    tree = SubLinkTree.read(partial, root=(99, 7))
    assert len(tree.main_branch((99, 7))) == 3
    with pytest.raises(KeyError, match="outside"):
        tree.progenitors((99, 7))


def test_external_first_pointer_does_not_hide_sibling_cycles():
    from pynbodyext.sublink import SubLinkTree

    data = columns()
    base = int(data["SubhaloID"][-1])
    data["FirstProgenitorID"][-1] = 42
    data["NextProgenitorID"][2] = base + 1
    with pytest.raises(ValueError, match="cyc"):
        SubLinkTree.read(data)


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_duration_is_not_a_catalogue_key(unit):
    from pynbodyext._sublink_io import validate_key

    with pytest.raises(ValueError, match="integer pair"):
        validate_key((np.timedelta64(1, unit), 0))
