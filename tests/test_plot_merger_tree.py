"""SubLink trees are laid out by leaf count, with the snapshot axis intact."""

import subprocess
import sys

import numpy as np
import pytest
from matplotlib.figure import Figure

from pynbodyext.sublink import SubLinkNode, SubLinkTree
from pynbodyext.plot.merger_tree import layout_merger_tree, plot_merger_tree


def _columns():
    # Scrambled rows. At the root the first progenitor comes before the
    # lower-ID sibling and skips a snapshot. The same SubfindID occurs twice.
    base = 2**53 + 1
    return {
        "SubhaloID": [base + 12, base + 4, base + 99, base, base + 74],
        "SnapNum": [94, 98, 97, 99, 96],
        "SubfindID": [7, 12, 23, 7, 15],
        "DescendantID": [base + 99, base, base, -1, base + 99],
        "FirstProgenitorID": [-1, -1, base + 12, base + 99, -1],
        "NextProgenitorID": [base + 74, -1, base + 4, -1, -1],
    }


def test_layout_centres_each_branch_over_its_leaves_in_pointer_order():
    tree = SubLinkTree.read(_columns())
    layout = layout_merger_tree(tree, root=(99, 7))
    assert layout.positions == {
        (99, 7): (1, 99),
        (97, 23): (0.5, 97),
        (98, 12): (2, 98),
        (94, 7): (0, 94),
        (96, 15): (1, 96),
    }
    assert layout.main_branch == ((99, 7), (97, 23), (94, 7))
    assert set(layout.edges) == {((97, 23), (99, 7)), ((98, 12), (99, 7)), ((94, 7), (97, 23)), ((96, 15), (97, 23))}
    assert layout_merger_tree(SubLinkTree(reversed(list(tree))), root=(99, 7)) == layout


def test_root_selection_and_unavailable_progenitor_are_explicit():
    tree = SubLinkTree.read(_columns())
    with pytest.raises(ValueError, match="root"):
        layout_merger_tree(tree)
    with pytest.raises(KeyError):
        layout_merger_tree(tree, root=(99, 77))
    cropped = SubLinkTree(node for node in tree if node.key != (98, 12))
    ax = Figure().subplots()
    with pytest.raises(KeyError, match="outside"):
        plot_merger_tree(cropped, root=(99, 7), ax=ax)
    assert not ax.collections
    assert set(layout_merger_tree(cropped, root=(97, 23)).positions) == {(97, 23), (94, 7), (96, 15)}


def test_stored_root_works_without_catalogues_or_particle_loads(tmp_path):
    from pynbodyext import Database

    with Database(tmp_path / "trees.sqlite") as db:
        db.import_sublink(_columns(), name="spiral", revision="v1", root=(99, 7))
    with Database(tmp_path / "trees.sqlite", read_only=True) as db:
        db.bind_loader("default", lambda _: pytest.fail("loaded particles"))
        stored = db.tree("spiral", revision="v1")
        assert layout_merger_tree(stored) == layout_merger_tree(SubLinkTree.read(_columns()), root=(99, 7))
        assert layout_merger_tree(stored, root=(98, 12)).positions == {(98, 12): (0, 98)}


def test_plot_preserves_the_snapshot_spacing_and_marks_skipped_links():
    tree = SubLinkTree.read(_columns())
    ax = Figure().subplots()
    assert plot_merger_tree(tree, root=(99, 7), labels=True, ax=ax) is ax
    assert ax.get_ylabel() == "Snapshot"
    assert sorted(label.get_text() for label in ax.texts) == ["12", "15", "23", "7", "7"]
    layout = layout_merger_tree(tree, root=(99, 7))
    lines, nodes = ax.collections
    np.testing.assert_allclose(nodes.get_offsets(), list(layout.positions.values()))
    assert len(lines.get_segments()) == len(layout.edges)
    for segment, (_, dashes), (a, b) in zip(lines.get_segments(), lines.get_linestyles(), layout.edges, strict=True):
        np.testing.assert_allclose(segment[[0, -1]], [layout.positions[a], layout.positions[b]])
        assert (dashes is not None) == (b[0] - a[0] > 1)
    assert len(np.unique(nodes.get_facecolors(), axis=0)) == 2


def test_plot_leaf_needs_no_edges():
    ax = Figure().subplots()
    plot_merger_tree(SubLinkTree.read(_columns()), root=(94, 7), ax=ax)
    np.testing.assert_allclose(ax.collections[-1].get_offsets(), [[0, 94]])
    assert not ax.texts


def test_long_branch_does_not_use_python_recursion():
    tree = SubLinkTree(SubLinkNode(i, i, 0, i + 1 if i < 1500 else -1, i - 1) for i in range(1501))
    layout = layout_merger_tree(tree, root=(1500, 0))
    assert len(layout.positions) == len(layout.main_branch) == 1501
    assert len(layout.edges) == 1500


def test_layout_import_does_not_load_pyplot_core_or_the_database():
    code = (
        "import sys; from pynbodyext.plot.merger_tree import layout_merger_tree; "
        "assert not {'matplotlib.pyplot', 'sqlalchemy', 'pynbodyext.calculate', 'pynbodyext.database'} & sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
