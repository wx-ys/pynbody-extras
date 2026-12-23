"""Lay out SubLink ancestry by leaf count and draw it on a snapshot axis."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - runtime layout annotations
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from matplotlib.axes import Axes
else:
    from typing import ForwardRef

    def _axes_type():
        from matplotlib.axes import Axes

        return Axes

    # Reading layout annotations alone should not initialize the drawing stack.
    Axes = ForwardRef("_axes_type()")

Key = tuple[int, int]

__all__ = ["MergerTreeLayout", "layout_merger_tree", "plot_merger_tree"]


class _TreeNode(Protocol):
    @property
    def key(self) -> Key: ...


class _Tree(Protocol):
    """Read only the topology needed for drawing, independently of its owner."""

    def __getitem__(self, key: Key, /) -> _TreeNode: ...
    def progenitors(self, key: Key, /) -> tuple[_TreeNode, ...]: ...
    def main_branch(self, key: Key, /) -> tuple[_TreeNode, ...]: ...


@dataclass(frozen=True, slots=True)
class MergerTreeLayout:
    """Coordinates and links for one root and all its recorded progenitors.

    Attributes
    ----------
    positions : Mapping[Key, tuple[float, int]]
        Node keys mapped to (horizontal coordinate, snapshot number).
    edges : tuple[tuple[Key, Key], ...]
        Ordered progenitor and direct descendant pairs.
    main_branch : tuple[Key, ...]
        Root followed by its first progenitors.

    See Also
    --------
    layout_merger_tree : Compute positions from the progenitor links.

    Notes
    -----
    All keys are (SnapNum, SubfindID) pairs. ``positions`` maps each key to
    (horizontal position, SnapNum). ``edges`` pairs progenitors with their
    direct descendants. ``main_branch`` starts at the root and runs backwards
    in time along the FirstProgenitorID links.

    The horizontal coordinate separates branches for readability. Vertical spacing
    follows snapshot indices. Convert indices to physical times before estimating
    merger durations.

    Examples
    --------
    Use tree, a SubLink tree rooted at (99, 7) with first progenitor (97, 8).

    >>> from pynbodyext.plot.merger_tree import MergerTreeLayout
    >>> from pynbodyext.plot.merger_tree import layout_merger_tree
    >>> l = layout_merger_tree(tree, root=(99, 7))
    >>> assert isinstance(l, MergerTreeLayout) and l.positions[(97, 8)][1] == 97
    """

    positions: Mapping[Key, tuple[float, int]]
    edges: tuple[tuple[Key, Key], ...]
    main_branch: tuple[Key, ...]


def layout_merger_tree(tree: _Tree, root: Key | None = None) -> MergerTreeLayout:
    """Give each leaf one column, centring each later subhalo over its full span.

    Parameters
    ----------
    tree : SubLinkTree or StoredTree
        Validated topology. Only the progenitor links of the chosen root are
        traversed, in the order provided by ``tree.progenitors``.
    root : tuple of int, optional
        (SnapNum, SubfindID) to start from. Required unless the stored tree
        has a root selected at import.

    Returns
    -------
    MergerTreeLayout
        Leaf columns start at zero. The vertical coordinate is the recorded
        snapshot number, including any jumps between snapshots.

    Raises
    ------
    KeyError
        The root or a required progenitor lies outside the tree or cutout.

    See Also
    --------
    pynbodyext.sublink.SubLinkTree : Validate topology from pointer columns.
    plot_merger_tree : Draw the resulting ancestry in snapshot coordinates.

    Notes
    -----
    Place each parent halfway between its outermost descendant leaf columns
    in the plotted ancestry. Snapshot gaps remain gaps, so vertical distance
    is not a physical time interval.

    Examples
    --------
    >>> from pynbodyext.sublink import SubLinkTree
    >>> tree = SubLinkTree.read(
    ...     dict(
    ...         SubhaloID=[10, 11],
    ...         SnapNum=[99, 97],
    ...         SubfindID=[7, 3],
    ...         DescendantID=[-1, 10],
    ...         FirstProgenitorID=[11, -1],
    ...         NextProgenitorID=[-1, -1],
    ...     )
    ... )
    >>> from pynbodyext.plot.merger_tree import layout_merger_tree
    >>> layout = layout_merger_tree(tree, root=(99, 7))
    >>> assert layout.positions[97, 3] == (0, 97)
    """
    if root is None:
        root = getattr(tree, "root_key", None)
    if root is None:
        raise ValueError("choose a root (SnapNum, SubfindID) for this tree")

    positions: dict[Key, tuple[float, int]] = {}
    edges: list[tuple[Key, Key]] = []
    # A second visit closes the interval of leaves below a branching node.
    pending: list[tuple[Key, int | None]] = [(tree[root].key, None)]
    column = 0
    while pending:
        key, start = pending.pop()
        if start is None:
            start = column
            children = tree.progenitors(key)
            if children:
                edges.extend((child.key, key) for child in children)
                pending.append((key, start))
                pending.extend((child.key, None) for child in reversed(children))
                continue
            column += 1
        positions[key] = ((start + column - 1) / 2, key[0])

    main_branch = tuple(node.key for node in tree.main_branch(root))
    return MergerTreeLayout(MappingProxyType(positions), tuple(edges), main_branch)


def plot_merger_tree(
    tree: _Tree,
    root: Key | None = None,
    *,
    ax: Axes | None = None,
    labels: bool = False,
    main_color: str = "#00796B",
    branch_color: str = "#536D94",
) -> Axes:
    """Draw a merger tree with the latest snapshot at the top.

    Parameters
    ----------
    tree : SubLinkTree or StoredTree
        Validated topology. Drawing needs no particle or catalogue data.
    root : tuple of int, optional
        (SnapNum, SubfindID) of the final descendant. Defaults to the root
        selected when importing a stored tree, if present.
    ax : matplotlib.axes.Axes, optional
        Destination panel. By default create a new figure and panel.
    labels : bool, default False
        Annotate every marker with its snapshot-local SubfindID.
    main_color, branch_color : str, optional
        Colours of the main branch and all other branches, respectively.

    Returns
    -------
    matplotlib.axes.Axes
        The destination panel with the links and markers.

    See Also
    --------
    layout_merger_tree : Inspect snapshot spacing and edges without drawing.

    Notes
    -----
    A dashed link spans skipped snapshots. Only recorded subhalos have
    markers. A missing progenitor in a cutout raises ``KeyError`` before
    anything is drawn.

    The vertical coordinate is a snapshot number. Unequal physical time intervals
    require a separate index-to-time mapping. Branch spacing has no spatial units.

    Examples
    --------
    Use a measured SubLink tree named tree with the subhalo (99, 7).

    >>> from pynbodyext.plot.merger_tree import plot_merger_tree
    >>> ax = plot_merger_tree(tree, root=(99, 7), labels=True)
    >>> _ = ax.set_title("Ancestry of subhalo 7")
    >>> assert len(ax.texts) > 0 and 99 <= ax.get_ylim()[1]
    """
    layout = layout_merger_tree(tree, root)
    from matplotlib.collections import LineCollection
    from matplotlib.ticker import MaxNLocator

    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(layout="constrained")

    main = set(layout.main_branch)
    points = layout.positions
    if layout.edges:
        segments = []
        for child, parent in layout.edges:
            x, y = points[child]
            # A skipped link stays in its branch until just below the merger.
            bend = [(x, parent[0] - 1)] if parent[0] - y > 1 else []
            segments.append([(x, y), *bend, points[parent]])
        lines = LineCollection(
            segments,
            colors=[main_color if a in main else branch_color for a, _ in layout.edges],
            linewidths=[2 if a in main else 1.2 for a, _ in layout.edges],
            linestyles=["dashed" if b[0] - a[0] > 1 else "solid" for a, b in layout.edges],
        )
        ax.add_collection(lines)
    xs, ys = zip(*points.values(), strict=True)
    ax.scatter(
        xs,
        ys,
        s=[70 if key in main else 39 for key in points],
        color=[main_color if key in main else branch_color for key in points],
        edgecolors=ax.get_facecolor(),
        linewidths=1,
        zorder=3,
    )
    if labels:
        root_key = layout.main_branch[0]
        for key, xy in points.items():
            left = xy[0] < points[root_key][0]
            offset = (-7, 0) if left else (7, 0)
            alignment = "right" if left else "left"
            ax.annotate(
                str(key[1]),
                xy,
                xytext=(0, 11) if key == root_key else offset,
                textcoords="offset points",
                ha="center" if key == root_key else alignment,
                va="center",
                fontsize="small",
                bbox={"facecolor": ax.get_facecolor(), "edgecolor": "none", "pad": 0.5},
            )

    if not ax.get_ylabel():
        ax.set_ylabel("Snapshot")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.margins(x=0.12, y=0.08)
    if not layout.edges:
        ax.set_ylim(ys[0] - 0.5, ys[0] + 0.5)
    return ax
