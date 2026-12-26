"""SubLink topology. A pointer ID and a snapshot-local catalogue ID are distinct."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ._sublink_io import read_columns, validate_key

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping
    from os import PathLike

Key = tuple[int, int]


@dataclass(frozen=True, slots=True)
class SubLinkNode:
    """One SubLink row linking a snapshot-local subhalo to tree-wide pointer IDs.

    Attributes
    ----------
    subhalo_id : int
        Unique SubhaloID for following pointers within the loaded topology.
    snap_num : int
        Output number of this subhalo.
    subfind_id : int
        Catalogue index within that output. It can recur at other outputs.
    descendant_id : int
        Pointer to the later descendant or -1 at a terminal node.
    first_progenitor_id : int
        Pointer to the main progenitor or -1 at a leaf.
    tree_id : int or None
        Source TreeID, absent when the column was omitted.
    next_progenitor_id : int or None
        Pointer to the next sibling, -1 at the end or None without the column.

    See Also
    --------
    SubLinkTree : Validate nodes and follow links by catalogue key.

    Notes
    -----
    The key property gives (SnapNum, SubfindID). A nonnegative pointer
    can refer to a row outside the loaded cutout. Retaining the integer
    identity avoids rounding large pointer IDs in floating-point arrays.

    Examples
    --------
    >>> from pynbodyext.sublink import SubLinkNode
    >>> row = SubLinkNode(10, 99, 7, -1, 11)
    >>> assert row.key == (99, 7) and row.first_progenitor_id == 11
    """

    subhalo_id: int
    snap_num: int
    subfind_id: int
    descendant_id: int
    first_progenitor_id: int
    tree_id: int | None = None
    next_progenitor_id: int | None = None

    @property
    def key(self) -> Key:
        """Return (SnapNum, SubfindID) for catalogue lookup in a SubLinkTree."""
        return self.snap_num, self.subfind_id


class SubLinkTree:
    """Index a SubLink tree or forest by (SnapNum, SubfindID) without loading particles.

    Use the constructor for existing nodes and read for source columns.
    The topology stores links and catalogue identities independently of
    any measured galaxy masses or simulation particle arrays.

    Parameters
    ----------
    nodes : iterable of SubLinkNode
        Nonempty set of rows with unique SubhaloID and catalogue key.

    Returns
    -------
    SubLinkTree
        Indexed topology. Subscription by catalogue key gives a SubLinkNode.
        Iteration follows the input nodes, which can be out of time order.

    Raises
    ------
    ValueError
        Rows have duplicate or invalid identities, inconsistent links or
        incompatible tree IDs. Loaded descendants must be later in time.

    See Also
    --------
    SubLinkTree.read : Build the topology from HDF5 or in-memory columns.
    SubLinkTree.main_branch : Trace the recorded first progenitors.
    pynbodyext.plot.merger_tree.layout_merger_tree : Arrange a chosen ancestry.

    Notes
    -----
    The indexes map pointer IDs and catalogue keys to nodes and group
    incoming links by descendant ID. Only included rows can be validated.
    A cutout may retain a pointer to a missing row. Following it raises
    KeyError, whereas an explicit -1 marks the end of a chain.

    Examples
    --------
    >>> from pynbodyext.sublink import SubLinkNode, SubLinkTree
    >>> parent = SubLinkNode(11, 97, 3, 10, -1)
    >>> final = SubLinkNode(10, 99, 7, -1, 11)
    >>> tree = SubLinkTree([parent, final])
    >>> assert tree[99, 7] is final and tree.descendant(parent.key) is final
    """

    _by_id: Mapping[int, SubLinkNode]
    _by_key: Mapping[Key, SubLinkNode]
    _incoming: Mapping[int, tuple[SubLinkNode, ...]]

    @staticmethod
    def read(source: str | PathLike[str] | Mapping[str, Any], *, root: Key | None = None) -> SubLinkTree:
        """Read one SubLink HDF5 file or loadTree mapping, optionally retaining one ancestry.

        Parameters
        ----------
        source : path-like or mapping
            One file or aligned one-dimensional integer columns named
            SubhaloID, SnapNum, SubfindID, DescendantID and FirstProgenitorID.
            TreeID, NextProgenitorID and LastProgenitorID are optional.
            Integer values must fit the signed 64-bit range.
        root : tuple of int, optional
            (SnapNum, SubfindID) to retain with its available progenitors.
            Omit to keep the full input forest.

        Returns
        -------
        SubLinkTree
            Topology detached from the source file. Pointers across the
            requested boundary keep their original IDs.

        Raises
        ------
        KeyError
            The requested root is absent.
        ValueError
            The root is ambiguous, a required column is missing, or the
            columns, subtree interval or links are inconsistent.

        See Also
        --------
        SubLinkTree.main_branch : Retrieve the ordered main branch.
        SubLinkTree.ancestors : Visit every earlier branch in depth-first order.

        Notes
        -----
        With a root and LastProgenitorID, locate the root by scanning
        catalogue keys and read its contiguous depth-first interval. Without
        that index all topology rows are loaded before selecting incoming
        links. A shortened main-branch mapping can retain original interval
        endpoints. It cannot establish the absence of secondary branches.

        Examples
        --------
        >>> from pynbodyext.sublink import SubLinkTree
        >>> data = dict(SubhaloID=[10, 11], SnapNum=[99, 97], SubfindID=[7, 3],
        ...             DescendantID=[-1, 10], FirstProgenitorID=[11, -1])
        >>> cut = SubLinkTree.read(data, root=(97, 3))
        >>> assert len(cut) == 1 and cut[97, 3].descendant_id == 10
        """
        data = read_columns(source, root=root)
        rows = (
            SubLinkNode(
                subhalo_id=int(data["SubhaloID"][i]),
                snap_num=int(data["SnapNum"][i]),
                subfind_id=int(data["SubfindID"][i]),
                descendant_id=int(data["DescendantID"][i]),
                first_progenitor_id=int(data["FirstProgenitorID"][i]),
                tree_id=int(data["TreeID"][i]) if "TreeID" in data else None,
                next_progenitor_id=int(data["NextProgenitorID"][i]) if "NextProgenitorID" in data else None,
            )
            for i in range(len(data["SubhaloID"]))
        )
        tree = SubLinkTree(rows)
        if root is None:
            return tree
        # A mapping may have no LastProgenitorID column. Traverse incoming
        # edges to restrict it to the requested subtree, preserving boundary IDs.
        selected = [tree[root]]
        for node in selected:
            selected.extend(tree._incoming.get(node.subhalo_id, ()))
        return tree if len(selected) == len(tree) else SubLinkTree(selected)

    def __init__(self, nodes: Iterable[SubLinkNode]) -> None:
        if isinstance(nodes, SubLinkTree):
            # A stored view can reuse all three immutable topology indexes.
            self._by_id, self._by_key, self._incoming = nodes._by_id, nodes._by_key, nodes._incoming
            return
        by_id: dict[int, SubLinkNode] = {}
        by_key: dict[Key, SubLinkNode] = {}
        incoming: dict[int, list[SubLinkNode]] = defaultdict(list)
        for node in nodes:
            if node.key in by_key or node.subhalo_id in by_id:
                raise ValueError(f"duplicate SubLink ID or catalogue key at {node.key}")
            if min(node.subhalo_id, *node.key) < 0 or (node.tree_id is not None and node.tree_id < 0):
                raise ValueError(f"negative SubLink identity at {node.key}")
            by_id[node.subhalo_id] = by_key[node.key] = node
            if node.descendant_id != -1:
                incoming[node.descendant_id].append(node)
        if not by_id:
            raise ValueError("empty SubLink tree")
        self._by_id = MappingProxyType(by_id)
        self._by_key = MappingProxyType(by_key)
        self._incoming = MappingProxyType({key: tuple(group) for key, group in incoming.items()})
        del incoming
        visited: set[int] = set()
        for node in self:
            if node.next_progenitor_id is not None and node.subhalo_id not in visited:
                # A cutout can hide the head of a loaded sibling chain.
                chain: set[int] = set()
                current: SubLinkNode | None = node
                while current is not None and current.subhalo_id not in visited:
                    if current.subhalo_id in chain:
                        raise ValueError(f"SubLink sibling cycle at {current.key}")
                    chain.add(current.subhalo_id)
                    pointer = current.next_progenitor_id
                    current = by_id.get(pointer) if pointer is not None else None
                visited.update(chain)
            self._validate(node)
            if node.subhalo_id in self._incoming and node.next_progenitor_id is not None:
                try:
                    self.progenitors(node.key)
                except KeyError:
                    # Cutouts may omit a sibling. Traversal reports that boundary.
                    pass

    def _validate(self, node: SubLinkNode) -> None:
        for pointer in (node.descendant_id, node.first_progenitor_id, node.next_progenitor_id):
            if pointer is None:
                continue
            target = self._by_id.get(pointer)
            if pointer < -1 or (target is not None and node.tree_id != target.tree_id):
                raise ValueError(f"invalid SubLink pointer or TreeID at {node.key}")
        descendant = self._by_id.get(node.descendant_id)
        if descendant is not None and descendant.snap_num <= node.snap_num:
            raise ValueError(f"descendant must be later than {node.key}")
        first = self._by_id.get(node.first_progenitor_id)
        if first is not None and first.descendant_id != node.subhalo_id:
            raise ValueError(f"FirstProgenitorID contradicts DescendantID at {node.key}")
        if node.first_progenitor_id == -1 and node.subhalo_id in self._incoming:
            raise ValueError(f"missing first progenitor at {node.key}")
        if node.next_progenitor_id is not None:
            sibling = self._by_id.get(node.next_progenitor_id)
            if sibling and (sibling is node or sibling.descendant_id != node.descendant_id):
                raise ValueError(f"invalid sibling at {node.key}")

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self) -> Iterator[SubLinkNode]:
        """Iterate over the stored nodes in input order without following tree pointers."""
        return iter(self._by_id.values())

    def __getitem__(self, key: Key) -> SubLinkNode:
        """Look up a tree node by its validated snapshot number and SubfindID pair."""
        validate_key(key)
        return self._by_key[key]

    def _follow(self, pointer: int) -> SubLinkNode:
        if pointer not in self._by_id:
            raise KeyError(f"SubLink ID {pointer} is outside this tree or cutout")
        return self._by_id[pointer]

    def descendant(self, key: Key) -> SubLinkNode | None:
        """Follow the direct descendant of a snapshot-local subhalo.

        Parameters
        ----------
        key : tuple of int
            Earlier subhalo identified by (SnapNum, SubfindID).

        Returns
        -------
        SubLinkNode or None
            Later row, or None when DescendantID equals -1.

        Raises
        ------
        KeyError
            The starting key or its recorded descendant is outside the tree.

        See Also
        --------
        SubLinkTree.progenitors : Follow incoming links in the reverse direction.

        Notes
        -----
        A direct descendant link may span several snapshot numbers.
        The time elapsed must be obtained from the snapshot clock.

        Examples
        --------
        >>> from pynbodyext.sublink import SubLinkTree
        >>> tree = SubLinkTree.read(dict(SubhaloID=[10, 11], SnapNum=[99, 97],
        ...     SubfindID=[7, 3], DescendantID=[-1, 10],
        ...     FirstProgenitorID=[11, -1], NextProgenitorID=[-1, -1]))
        >>> assert tree.descendant((97, 3)).key == (99, 7)
        >>> assert tree.descendant((99, 7)) is None
        """
        pointer = self[key].descendant_id
        return None if pointer == -1 else self._follow(pointer)

    def progenitors(self, key: Key) -> tuple[SubLinkNode, ...]:
        """List the direct progenitors of a subhalo with the main progenitor first.

        Parameters
        ----------
        key : tuple of int
            Descendant identified by (SnapNum, SubfindID).

        Returns
        -------
        tuple of SubLinkNode
            Immediate progenitors in link order, empty for a leaf.

        Raises
        ------
        KeyError
            The key or a required progenitor lies outside the loaded topology.

        See Also
        --------
        SubLinkTree.ancestors : Recurse through all levels of the ancestry.

        Notes
        -----
        Follow FirstProgenitorID and then NextProgenitorID. When sibling
        pointers were omitted, keep the main progenitor first and sort the
        other available rows by SubhaloID. This fallback cannot detect
        omitted siblings. The progenitors can occur at different snapshots.

        Examples
        --------
        >>> from pynbodyext.sublink import SubLinkTree
        >>> tree = SubLinkTree.read(dict(SubhaloID=[10, 11, 12], SnapNum=[99, 97, 98],
        ...     SubfindID=[7, 3, 3], DescendantID=[-1, 10, 10],
        ...     FirstProgenitorID=[11, -1, -1], NextProgenitorID=[-1, 12, -1]))
        >>> assert [p.key for p in tree.progenitors((99, 7))] == [(97, 3), (98, 3)]
        """
        node = self[key]
        children = self._incoming.get(node.subhalo_id, ())
        pointer = node.first_progenitor_id
        if pointer == -1:
            return ()
        first = self._follow(pointer)
        if first.next_progenitor_id is None:
            others = (child for child in children if child is not first)
            return (first, *sorted(others, key=lambda child: child.subhalo_id))
        ordered: list[SubLinkNode] = []
        while pointer != -1:
            child = self._follow(pointer)
            if len(ordered) >= len(children) or child.next_progenitor_id is None:
                raise ValueError(f"inconsistent sibling chain at {key}")
            ordered.append(child)
            pointer = child.next_progenitor_id
        if len(ordered) != len(children):
            raise ValueError(f"incomplete sibling chain at {key}")
        return tuple(ordered)

    def main_branch(self, key: Key) -> tuple[SubLinkNode, ...]:
        """Trace the requested subhalo and its first progenitors back in time.

        Parameters
        ----------
        key : tuple of int
            Starting (SnapNum, SubfindID), included in the result.

        Returns
        -------
        tuple of SubLinkNode
            Rows in decreasing snapshot order down to the first leaf.

        Raises
        ------
        KeyError
            The start or a referenced first progenitor is missing from the cutout.

        See Also
        --------
        SubLinkTree.mergers : Identify encounters along this branch.
        SubLinkTree.ancestors : Include secondary branches.

        Notes
        -----
        Follow FirstProgenitorID until -1. The source tree determines the
        main progenitor. No instantaneous mass ranking is performed.
        Snapshot gaps are retained, so reverse the sequence for chronological
        analysis and use cosmic times when taking rates.

        Examples
        --------
        >>> from pynbodyext.sublink import SubLinkTree
        >>> tree = SubLinkTree.read(dict(SubhaloID=[10, 11], SnapNum=[99, 97],
        ...     SubfindID=[7, 3], DescendantID=[-1, 10],
        ...     FirstProgenitorID=[11, -1], NextProgenitorID=[-1, -1]))
        >>> path = tree.main_branch((99, 7))
        >>> assert [row.key for row in path] == [(99, 7), (97, 3)]
        """
        path = [self[key]]
        while (pointer := path[-1].first_progenitor_id) != -1:
            path.append(self._follow(pointer))
        return tuple(path)

    def mergers(self, key: Key) -> Iterator[SubLinkNode]:
        """Yield main-branch descendants with multiple direct progenitors.

        Parameters
        ----------
        key : tuple of int
            Root (SnapNum, SubfindID) of the branch to search.

        Yields
        ------
        SubLinkNode
            One descendant per detected merger in decreasing snapshot order.

        Raises
        ------
        KeyError
            The root or a required link is outside the available topology.

        See Also
        --------
        SubLinkTree.progenitors : Inspect each detected group of progenitors.
        pynbodyext.properties.merger_changes : Compare branch measurements around mergers.

        Notes
        -----
        A merger requires more than one immediate progenitor. The test has
        no mass cut and assigns the event to the descendant output. A tree
        restricted to the main branch can lack the secondary links needed
        for this test.

        Examples
        --------
        >>> from pynbodyext.sublink import SubLinkTree
        >>> tree = SubLinkTree.read(dict(SubhaloID=[10, 11, 12], SnapNum=[99, 97, 98],
        ...     SubfindID=[7, 3, 3], DescendantID=[-1, 10, 10],
        ...     FirstProgenitorID=[11, -1, -1], NextProgenitorID=[-1, 12, -1]))
        >>> assert [row.key for row in tree.mergers((99, 7))] == [(99, 7)]
        """
        for node in self.main_branch(key):
            if len(self.progenitors(node.key)) > 1:
                yield node

    def ancestors(self, key: Key) -> Iterator[SubLinkNode]:
        """Walk all earlier branches in depth-first order, excluding the starting node.

        Parameters
        ----------
        key : tuple of int
            Starting descendant (SnapNum, SubfindID).

        Yields
        ------
        SubLinkNode
            Available progenitors, recursively visiting the first branch first.

        Raises
        ------
        KeyError
            A required starting key or progenitor pointer is absent.

        See Also
        --------
        SubLinkTree.main_branch : Retain only the first progenitor chain.

        Notes
        -----
        An explicit stack visits each node before its own progenitors.
        The resulting snapshot numbers can increase on returning to a sibling.
        Use a snapshot clock to compare epochs across different branches.

        Examples
        --------
        >>> from pynbodyext.sublink import SubLinkTree
        >>> tree = SubLinkTree.read(dict(SubhaloID=[10, 11, 12], SnapNum=[99, 97, 98],
        ...     SubfindID=[7, 3, 3], DescendantID=[-1, 10, 10],
        ...     FirstProgenitorID=[11, -1, -1], NextProgenitorID=[-1, 12, -1]))
        >>> assert [n.snap_num for n in tree.ancestors((99, 7))] == [97, 98]
        """
        pending = list(reversed(self.progenitors(key)))
        while pending:
            node = pending.pop()
            yield node
            pending.extend(reversed(self.progenitors(node.key)))
