"""Graph traversal, node lookup, and tree rendering for :class:`Result`.

:class:`ResultQuery` is a stateless helper that operates on :class:`Result`
and :class:`ResultNode` objects produced by the evaluation engine.

All methods are static so they can be used without a class instance, but
:class:`Result` delegates to them via regular instance methods for convenience.

Responsibilities
----------------
- Node lookup by id, name, type, or predicate
- Parent/child/ancestor/descendant traversal
- Node tree and execution tree text rendering
- Visible-node limits and hidden-count helpers
- Performance and cache suffix generation
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.diagnostics.observer import format_observation_access
from pynbodyext.calculate.diagnostics.perf import PhaseRecord  # noqa: TC001 - runtime type hints
from pynbodyext.calculate.display import display_value, format_time, hidden_summary, subtree_nodes, tree_lines
from pynbodyext.calculate.interfaces import signature_type_name
from pynbodyext.util._type import class_path

from .enums import NodeStatus
from .exceptions import CycleError

if TYPE_CHECKING:
    from collections.abc import Callable

    from .result import Result, ResultNode
else:
    # The model registers its public types before loading the query helpers.
    from pynbodyext.util._type import annotation_names

    Result = annotation_names()["Result"]
    ResultNode = annotation_names()["ResultNode"]


class ResultQuery:
    """Traverse the recorded execution graph of a completed calculation.

    Resolve an individual node, examine all parents of a shared dependency,
    or walk the displayed tree with depth and child limits. Queries use the
    recorded graph and do not evaluate calculators.

    See Also
    --------
    ResultRepr : Format the selected nodes for display.

    Examples
    --------
    Use a two-star snapshot sim with masses 1 and 3 Msol. Look up the measured
    property by category and resolve its execution-local ID.

    >>> from pynbodyext.calculate.result.query import ResultQuery
    >>> from pynbodyext.properties import ParamSum
    >>> result = ParamSum("mass").run(sim)
    >>> nodes = ResultQuery.find_by_kind(result, "property")
    >>> assert len(nodes) == 1 and nodes[0] is result.root
    >>> assert ResultQuery.resolve_node(result, nodes[0].node_id) is result.root
    """
    @staticmethod
    def _short_class_name(path: str | None) -> str | None:
        if path is None:
            return None
        return path.rsplit(".", 1)[-1]

    @staticmethod
    def _reverse_parents(result: Result[Any], node_id: str) -> list[ResultNode]:
        return [candidate for candidate in result.nodes.values() if node_id in candidate.children]

    @staticmethod
    def _relational_find(result: Result[Any], rel: str, resolved: ResultNode) -> list[ResultNode]:
        if rel == "parents":
            return ResultQuery.parents_of(result, resolved)
        if rel == "children":
            return ResultQuery.children_of(result, resolved)
        if rel == "ancestors":
            return ResultQuery.ancestors_of(result, resolved)
        if rel == "descendants":
            return ResultQuery.descendants_of(result, resolved)
        if rel == "root":
            return [result.root]
        raise ValueError(f"unknown relation {rel!r}; expected parents/children/ancestors/descendants/root")

    @staticmethod
    def find(result: Result[Any], query: Any, relative_to: str | ResultNode | None = None) -> list[ResultNode]:
        """Find recorded nodes by a query or follow a named relationship from a given node."""
        if relative_to is not None:
            resolved = ResultQuery.resolve_node(result, relative_to)
            return ResultQuery._relational_find(result, query, resolved)

        def predicates() -> Callable[[ResultNode], bool] | None:  # noqa: PLR0911
            if query in ("errors", "error"):
                return lambda node: node.run.error is not None
            if query in ("*", "all"):
                return lambda node: True
            if result._is_node(query):
                return lambda node: node.node_id == query.node_id
            if isinstance(query, str):
                return lambda node: query in {
                    node.name,
                    node.display_name,
                    node.class_info.calculator_type,
                    node.class_info.calculator_class_path,
                    node.class_info.semantic_calculator_class_path,
                    ResultQuery._short_class_name(node.class_info.calculator_class_path),
                    ResultQuery._short_class_name(node.class_info.semantic_calculator_class_path),
                }
            if isinstance(query, type):
                # A payload names a class by its signature name, the live node by
                # its class path; a class is matched under either.
                wanted = {class_path(query), signature_type_name(query)}
                class_name = query.__name__
                return lambda node: (
                    bool(
                        wanted & {node.class_info.semantic_calculator_class_path, node.class_info.calculator_class_path}
                    )
                    or node.class_info.calculator_type == class_name
                )
            for method in ("cache_key", "signature"):
                factory = getattr(query, method, None)
                if callable(factory):
                    try:
                        key = factory()
                    except TypeError:
                        continue
                    if isinstance(key, tuple):
                        return lambda node: node.signature == key
            if callable(query):
                return lambda node: bool(query(node))
            return None

        pred = predicates()
        if pred is None:
            raise TypeError(
                "query must be a ResultNode, string, calculator class, "
                "calculator instance, CalculatorSignature, or predicate"
            )
        return [node for node in result.nodes.values() if pred(node)]

    @staticmethod
    def resolve_node(result: Result[Any], node: str | ResultNode) -> ResultNode:
        """Resolve a recorded node by ID or output name, passing node objects through unchanged."""
        if result._is_node(node):
            return node
        if not isinstance(node, str):
            raise KeyError(node)
        if node in result.nodes:
            return result.nodes[node]
        if node in result.named:
            return result.named[node]
        raise KeyError(node)

    @staticmethod
    def parents_of(result: Result[Any], node: str | ResultNode) -> list[ResultNode]:
        """Resolve the node's parent IDs or infer its parents from recorded child links."""
        resolved = ResultQuery.resolve_node(result, node)
        if resolved.parent_ids:
            return [result.nodes[parent_id] for parent_id in resolved.parent_ids if parent_id in result.nodes]
        return ResultQuery._reverse_parents(result, resolved.node_id)

    @staticmethod
    def parent_of(result: Result[Any], node: str | ResultNode) -> ResultNode | None:
        """Return the sole parent or None for a root and reject ambiguous shared dependencies."""
        resolved = ResultQuery.resolve_node(result, node)
        parents = ResultQuery.parents_of(result, resolved)
        if not parents:
            return None
        if len(parents) != 1:
            raise ValueError(
                f"Node {resolved.node_id!r} has {len(parents)} parents; use "
                f"Result.find('parents', relative_to=...) for shared dependencies."
            )
        return parents[0]

    @staticmethod
    def children_of(result: Result[Any], node: str | ResultNode) -> list[ResultNode]:
        """Return immediate child records in the order of the node's stored child IDs."""
        resolved = ResultQuery.resolve_node(result, node)
        return [result.nodes[node_id] for node_id in resolved.children if node_id in result.nodes]

    @staticmethod
    def ancestors_of(result: Result[Any], node: str | ResultNode) -> list[ResultNode]:
        """Collect the node's direct and indirect parents, visiting each recorded node ID once."""
        return subtree_nodes(
            ResultQuery.parents_of(result, node),
            lambda parent: ResultQuery.parents_of(result, parent),
            key=lambda parent: parent.node_id,
        )

    @staticmethod
    def descendants_of(result: Result[Any], node: str | ResultNode) -> list[ResultNode]:
        """Collect the recorded dependencies reachable through the node's children."""
        return ResultQuery._subtree_nodes(result, ResultQuery.children_of(result, node))

    @staticmethod
    def display_children_of(result: Result[Any], node: str | ResultNode) -> list[ResultNode]:
        """Return the recorded children used to display the node in a result tree."""
        return ResultQuery.children_of(result, node)

    @staticmethod
    def phases_of(result: Result[Any], node: str | ResultNode) -> list[PhaseRecord]:
        """Return a list of the execution phases recorded for the selected node."""
        return list(ResultQuery.resolve_node(result, node).run.phases)

    @staticmethod
    def walk_depth_first(result: Result[Any]) -> list[ResultNode]:
        """Visit each path in pre-order, including repeated visits to shared children."""
        out: list[ResultNode] = []
        path: set[str] = set()
        stack = [(result.root, False)]
        while stack:
            current, leaving = stack.pop()
            if leaving:
                path.remove(current.node_id)
                continue
            if current.node_id in path:
                raise CycleError(f"cycle in result graph at node {current.node_id!r}")
            out.append(current)
            path.add(current.node_id)
            stack.append((current, True))
            stack.extend((child, False) for child in reversed(ResultQuery.children_of(result, current)))
        return out

    @staticmethod
    def find_by_kind(result: Result[Any], kind: str) -> list[ResultNode]:
        """Return recorded nodes whose kind matches the supplied string."""
        return [node for node in result.nodes.values() if str(node.kind) == kind]

    @staticmethod
    def find_error_nodes(result: Result[Any]) -> list[ResultNode]:
        """Return nodes whose run recorded an error."""
        return [node for node in result.nodes.values() if node.run.error is not None]

    @staticmethod
    def describe_node(result: Result[Any], node: str | ResultNode) -> str:
        """Describe the node's identity, status and recording policy as text."""
        resolved = ResultQuery.resolve_node(result, node)
        lines = [
            f"node_id: {resolved.node_id}",
            f"name: {resolved.name}",
            f"kind: {resolved.kind}",
            f"status: {resolved.status}",
            f"calculator_type: {resolved.class_info.calculator_type}",
            f"record_policy: {resolved.record.policy}",
            f"stored_value: {resolved.record.stored_value}",
            f"stored_raw: {resolved.record.stored_raw}",
            f"parents: {len(ResultQuery.parents_of(result, resolved))}",
            f"children: {len(resolved.children)}",
            f"phases: {len(resolved.run.phases)}",
        ]
        if resolved.class_info.semantic_calculator_class_path is not None:
            lines.append(f"semantic_class: {resolved.class_info.semantic_calculator_class_path}")
        if resolved.record.value_summary is not None:
            lines.append(f"value_type: {resolved.record.value_summary.python_type}")
            if resolved.record.value_summary.preview:
                lines.append(f"preview: {resolved.record.value_summary.preview}")
        if resolved.run.error is not None:
            lines.append(f"error: {resolved.run.error.error_type}: {resolved.run.error.message}")
        if resolved.run.observation is not None:
            lines.append(f"observer_events: {resolved.run.observation.event_count}")
            lines.append(f"observer_reads: {len(resolved.run.observation.reads)}")
            lines.append(f"observer_dirty: {len(resolved.run.observation.dirty_fields)}")
            lines.append(f"observer_deletes: {len(resolved.run.observation.deletes)}")
        return "\n".join(lines)

    @staticmethod
    def node_label(
        node: ResultNode,
        *,
        show_ids: bool = False,
        show_ref: bool = False,
        show_kind: bool = True,
        max_width: int | None = None,
    ) -> str:
        """Format the node label with optional kind, reference, ID and width limit."""
        label = node.label
        if show_kind:
            label = f"{label}<{node.kind}>"
        if show_ref:
            label = f"[{node.ref}] {label}"
        if show_ids:
            label = f"{label} [{node.node_id}]"
        if max_width is not None and len(label) > max_width:
            return label[: max_width - 3] + "..."
        return label

    @staticmethod
    def _subtree_nodes(result: Result[Any], roots: list[ResultNode]) -> list[ResultNode]:
        return subtree_nodes(
            roots, lambda node: ResultQuery.display_children_of(result, node), key=lambda node: node.node_id
        )

    @staticmethod
    def _hidden_count_label(result: Result[Any], roots: list[ResultNode]) -> str:
        return hidden_summary(
            roots, key=lambda node: node.node_id, children=lambda node: ResultQuery.display_children_of(result, node)
        )

    @staticmethod
    def _visible_tree_nodes(
        result: Result[Any], start: ResultNode, *, max_depth: int | None = None, max_children: int | None = None
    ) -> tuple[list[ResultNode], int]:
        """List unique report rows in first-visit order and count wholly hidden nodes."""
        visible: list[ResultNode] = []
        depths: dict[str, int] = {}
        hidden: list[ResultNode] = []
        stack = [(start, 0)]
        while stack:
            node, depth = stack.pop()
            previous = depths.get(node.node_id)
            if previous is None:
                visible.append(node)
            elif max_depth is None or previous <= depth:
                continue
            # A shorter route to a shared node can expose more of its subtree.
            depths[node.node_id] = depth
            children = ResultQuery.display_children_of(result, node)
            limit = 0 if max_depth is not None and depth >= max_depth else max_children
            if limit is not None:
                hidden.extend(children[limit:])
                children = children[:limit]
            stack.extend((child, depth + 1) for child in reversed(children))

        unseen = sum(node.node_id not in depths for node in ResultQuery._subtree_nodes(result, hidden))
        return visible, unseen

    @staticmethod
    def _node_elapsed_s(node: ResultNode) -> float | None:
        values = [phase.elapsed_s for phase in node.run.phases if phase.elapsed_s is not None]
        if not values:
            return None
        return sum(values)

    @staticmethod
    def _cache_events_by_node(result: Result[Any]) -> dict[str, dict[str, int]]:
        grouped: dict[str, dict[str, int]] = {}
        for event in result.diagnostics.cache():
            node_id = getattr(event, "node_id", None)
            if not node_id:
                continue
            node_events = grouped.setdefault(node_id, {})
            event_name = str(getattr(event, "event", ""))
            node_events[event_name] = node_events.get(event_name, 0) + 1
        return grouped

    @staticmethod
    def _cache_suffix(
        node: ResultNode, cache_events: dict[str, dict[str, int]], *, hit_occurrence: bool = False
    ) -> str:
        if hit_occurrence:
            return "hit"

        events = cache_events.get(node.node_id, {})
        parts: list[str] = []
        hits = events.get("hit", 0)
        stores = events.get("store", 0)
        if stores:
            parts.append("store" if stores == 1 else f"{stores} stores")
            if hits:
                parts.append(f"nhit={hits}")
        elif hits:
            parts.append("hit" if hits == 1 else f"{hits} hits")
        return "; ".join(parts)

    @staticmethod
    def _format_field_set(values: set[str], *, max_items: int = 4) -> str:
        if not values:
            return ""
        items = sorted(values)
        if len(items) <= max_items:
            return ",".join(items)
        hidden = len(items) - max_items
        return f"{','.join(items[:max_items])},+{hidden}"

    @staticmethod
    def _value_suffix(node: ResultNode) -> str:
        if node.record.value_summary is None:
            return ""
        summary = node.record.value_summary
        parts = [summary.python_type]
        if summary.shape is not None:
            parts.append(f"shape={summary.shape!r}")
        if summary.units is not None:
            parts.append(f"units={summary.units}")
        return " ".join(parts)

    @staticmethod
    def _execution_label(
        result: Result[Any],
        node: ResultNode,
        *,
        show_ids: bool,
        include_perf: bool,
        include_cache: bool,
        include_observer: bool,
        include_values: bool,
        cache_events: dict[str, dict[str, int]],
        hit_occurrence: bool = False,
    ) -> str:
        label = ResultQuery.node_label(node, show_ids=show_ids)
        parts: list[str] = []

        if hit_occurrence:
            return f"{label}  [cache=hit]"

        if node.run.error is not None:
            parts.append(f"error={node.run.error.error_type}")
        elif node.status != NodeStatus.OK:
            parts.append(f"status={display_value(node.status)}")

        if include_perf:
            elapsed = ResultQuery._node_elapsed_s(node)
            if elapsed is not None:
                parts.append(format_time(elapsed))

        if include_cache:
            cache_text = ResultQuery._cache_suffix(node, cache_events)
            if cache_text:
                parts.append(f"cache={cache_text}")

        if include_observer:
            access_text = format_observation_access(
                result.observations.of(node), read_items=3, dirty_items=3, delete_items=2
            )
            if access_text:
                parts.append(access_text)

        if include_values:
            value_text = ResultQuery._value_suffix(node)
            if value_text:
                parts.append(f"value={value_text}")

        if not parts:
            return label
        return f"{label}  [{'; '.join(parts)}]"

    @staticmethod
    def _hidden_execution_summary(
        result: Result[Any],
        roots: list[ResultNode],
        *,
        include_perf: bool,
        include_cache: bool,
        include_observer: bool,
        cache_events: dict[str, dict[str, int]],
    ) -> str:
        nodes = ResultQuery._subtree_nodes(result, roots)
        suffix = "node" if len(nodes) == 1 else "nodes"
        parts = [f"... {len(nodes)} {suffix} hidden"]

        if include_perf:
            elapsed_values = [ResultQuery._node_elapsed_s(node) for node in nodes]
            elapsed = sum(value for value in elapsed_values if value is not None)
            if elapsed:
                parts.append(format_time(elapsed))

        if include_cache:
            hits = sum(cache_events.get(node.node_id, {}).get("hit", 0) for node in nodes)
            stores = sum(cache_events.get(node.node_id, {}).get("store", 0) for node in nodes)
            cache_parts: list[str] = []
            if stores:
                cache_parts.append(f"{stores} store")
            if hits:
                cache_parts.append(f"nhit={hits}")
            if cache_parts:
                parts.append(f"cache={','.join(cache_parts)}")

        if include_observer:
            reads: set[str] = set()
            dirty_fields: set[str] = set()
            deletes: set[str] = set()
            for node in nodes:
                observation = result.observations.of(node)
                if observation is None:
                    continue
                reads.update(observation.reads)
                dirty_fields.update(observation.dirty_fields)
                deletes.update(observation.deletes)
            read_text = ResultQuery._format_field_set(reads, max_items=3)
            dirty_text = ResultQuery._format_field_set(dirty_fields, max_items=3)
            delete_text = ResultQuery._format_field_set(deletes, max_items=2)
            if read_text:
                parts.append(f"read={read_text}")
            if dirty_text:
                parts.append(f"dirty={dirty_text}")
            if delete_text:
                parts.append(f"del={delete_text}")

        return "  ".join(parts)

    @staticmethod
    def node_tree(
        result: Result[Any],
        node: str | ResultNode | None = None,
        *,
        show_ids: bool = False,
        max_depth: int | None = None,
        max_children: int | None = None,
    ) -> str:
        """Render a bounded text tree rooted at the result or a selected node."""
        start = result.root if node is None else ResultQuery.resolve_node(result, node)
        return "\n".join(
            tree_lines(
                start,
                children=lambda current: ResultQuery.display_children_of(result, current),
                label=lambda current: ResultQuery.node_label(current, show_ids=show_ids),
                hidden=lambda nodes: ResultQuery._hidden_count_label(result, nodes),
                max_depth=max_depth,
                max_children=max_children,
            )
        )

    @staticmethod
    def execution_tree(
        result: Result[Any],
        node: str | ResultNode | None = None,
        *,
        show_ids: bool = False,
        max_depth: int | None = None,
        max_children: int | None = None,
        include_perf: bool = True,
        include_cache: bool = True,
        include_observer: bool = True,
        include_values: bool = False,
    ) -> str:
        """Render the execution tree with selectable timing, cache, observation and value details."""
        start = result.root if node is None else ResultQuery.resolve_node(result, node)
        cache_events = ResultQuery._cache_events_by_node(result)
        # A shared node is expanded only where it is first rendered; any later
        # occurrence is a cache hit with no subtree. ``label`` decides which
        # occurrence that is (``tree_lines`` labels a line before asking for its
        # children), so ``children_of`` stays a pure query that is safe to call
        # more than once for the same line.
        labelled_nodes: set[str] = set()
        collapsed_nodes: set[str] = set()

        def label(current: ResultNode) -> str:
            hit_occurrence = current.node_id in labelled_nodes
            labelled_nodes.add(current.node_id)
            if hit_occurrence:
                collapsed_nodes.add(current.node_id)
            return ResultQuery._execution_label(
                result,
                current,
                show_ids=show_ids,
                include_perf=include_perf,
                include_cache=include_cache,
                include_observer=include_observer,
                include_values=include_values,
                cache_events=cache_events,
                hit_occurrence=hit_occurrence,
            )

        def hidden(current: list[ResultNode]) -> str:
            return ResultQuery._hidden_execution_summary(
                result,
                current,
                include_perf=include_perf,
                include_cache=include_cache,
                include_observer=include_observer,
                cache_events=cache_events,
            )

        def children_of(current: ResultNode) -> list[ResultNode]:
            if current.node_id in collapsed_nodes:
                return []
            return ResultQuery.display_children_of(result, current)

        return "\n".join(
            tree_lines(
                start, children=children_of, label=label, hidden=hidden, max_depth=max_depth, max_children=max_children
            )
        )
