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
    """A row in the source tree. -1 ends a link, None means an omitted column."""

    subhalo_id: int
    snap_num: int
    subfind_id: int
    descendant_id: int
    first_progenitor_id: int
    tree_id: int | None = None
    next_progenitor_id: int | None = None

    @property
    def key(self) -> Key:
        return self.snap_num, self.subfind_id


class SubLinkTree:
    """A tree or forest addressed by (SnapNum, SubfindID), independent of particle files."""

    _by_id: Mapping[int, SubLinkNode]
    _by_key: Mapping[Key, SubLinkNode]
    _incoming: Mapping[int, tuple[SubLinkNode, ...]]

    @staticmethod
    def read(source: str | PathLike[str] | Mapping[str, Any], *, root: Key | None = None) -> SubLinkTree:
        """Read one HDF5 file or loadTree mapping, optionally retaining one ancestry."""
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
        for node in self:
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
        return iter(self._by_id.values())

    def __getitem__(self, key: Key) -> SubLinkNode:
        validate_key(key)
        return self._by_key[key]

    def _follow(self, pointer: int) -> SubLinkNode:
        if pointer not in self._by_id:
            raise KeyError(f"SubLink ID {pointer} is outside this tree or cutout")
        return self._by_id[pointer]

    def descendant(self, key: Key) -> SubLinkNode | None:
        """Follow one direct link. A missing row is distinct from a terminal node."""
        pointer = self[key].descendant_id
        return None if pointer == -1 else self._follow(pointer)

    def progenitors(self, key: Key) -> tuple[SubLinkNode, ...]:
        """Immediate progenitors in SubLink order when sibling pointers are present."""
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
        """Include the requested subhalo and follow FirstProgenitorID back in time."""
        path = [self[key]]
        while (pointer := path[-1].first_progenitor_id) != -1:
            path.append(self._follow(pointer))
        return tuple(path)

    def mergers(self, key: Key) -> Iterator[SubLinkNode]:
        """Yield main-branch descendants with multiple direct progenitors, without a mass cut."""
        for node in self.main_branch(key):
            if len(self.progenitors(node.key)) > 1:
                yield node

    def ancestors(self, key: Key) -> Iterator[SubLinkNode]:
        """Walk every earlier branch in depth-first order, excluding the starting node."""
        pending = list(reversed(self.progenitors(key)))
        while pending:
            node = pending.pop()
            yield node
            pending.extend(reversed(self.progenitors(node.key)))
