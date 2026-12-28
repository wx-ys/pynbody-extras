"""Tree-labeling and rendering helpers for calculator dependency graphs.

These are pure functions that translate a calculator node (or a group of nodes)
into the multi-line tree strings shown by ``CalculatorBase.dependency_tree`` and
the node-tree report.  They operate on the duck-typed node surface — ``kind``,
``tree_label``, and ``children()`` — so they stay independent of the concrete
class hierarchy in :mod:`pynbodyext.calculate.nodes.base`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import is_dataclass
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.display import _INLINE_GRAPH_LIMIT, hidden_summary, tree_lines

if TYPE_CHECKING:
    from pynbodyext.calculate.nodes.base import CalculatorBase


def over_display_budget(root: CalculatorBase[Any, Any]) -> bool:
    """Bound the expanded recipe, including repeated references in a shared DAG.

    Tree labels and signatures may expand the same input at every use. Walking
    unique children or building a truncated tree would miss that cost. Count
    occurrences when queued, so the stack and the number of probes stay small.
    """
    pending = [(root, 1, 1)]
    remaining = _INLINE_GRAPH_LIMIT - 1
    while pending:
        node, depth, copies = pending.pop()
        if depth > 16:
            return True
        group = node._repr_group()
        if group is not None and group[1] * copies > remaining:
            return True
        scope = node.scope
        remaining -= (len(scope.transforms) + int(scope.filter is not None)) * copies
        if remaining < 0:
            return True
        pending.extend((child, depth + 1, copies) for child in scope.dependencies())
        declared = node.declared_dependencies()
        # A hand-written wrapper can encode each child twice, in both its
        # identity payload and its dependencies. Allow for this without
        # invoking signature_payload() or walking the child a second time.
        if group is None and not is_dataclass(node):
            copies *= 2
        remaining -= len(declared) * copies
        if remaining < 0:
            return True
        pending.extend((child, depth + 1, copies) for child in declared)
        if node.dynamic_param_specs:
            # Declarative nodes also expose their dynamic fields as declared
            # dependencies. Match one occurrence at a time across the two lists.
            covered = Counter(map(id, declared))
            for child in node.dynamic_param_dependencies():
                if covered[id(child)]:
                    covered[id(child)] -= 1
                    continue
                remaining -= copies
                if remaining < 0:
                    return True
                pending.append((child, depth + 1, copies))
    return False


def kind_label(kind: str, *, compact: bool) -> str:
    """Return a human label for *kind*, optionally shortened in compact mode."""
    if not compact:
        return kind
    return {"property": "prop", "filter": "filt", "transform": "trans", "calculator": "calc", "combined": "comb"}.get(
        kind, kind
    )


def label_for(node: CalculatorBase[Any, Any], *, show_inputs: bool, compact_kinds: bool) -> str:
    """Build the ``name<kind>`` label for a tree entry, optionally with init args."""
    from pynbodyext.calculate.result.signature import calculator_pretty_init_args

    label = node.tree_label

    if show_inputs:
        init_text = calculator_pretty_init_args(node)
        if init_text:
            label = f"{label}({init_text})"

    kind = kind_label(node.kind, compact=compact_kinds)
    return f"{label}<{kind}>"


def children_of(node: CalculatorBase[Any, Any]) -> list[CalculatorBase[Any, Any]]:
    """The child nodes of *node*, as the tree walkers want them."""
    return node.children()


def hidden_label(children: list[CalculatorBase[Any, Any]]) -> str:
    """Describe *children* that are elided from a truncated tree."""
    return hidden_summary(children, key=id, children=children_of)


def render_tree(
    node: CalculatorBase[Any, Any],
    *,
    max_depth: int | None = None,
    max_children: int | None = None,
    show_inputs: bool = True,
    compact_kinds: bool = True,
) -> str:
    """Render *node* and its dependencies as a multi-line dependency tree.

    The tree ``CalculatorBase.dependency_tree`` shows.  ``max_depth`` /
    ``max_children`` truncate a large graph (elided subtrees are summarised),
    which is why the parameterised builder lives here rather than on the
    attribute itself.

    The walk itself comes from :func:`pynbodyext.calculate.display.tree_lines`,
    which the result trees share, so this function only decides what a node's
    label looks like.
    """
    lines = tree_lines(
        node,
        children=children_of,
        label=lambda current: label_for(current, show_inputs=show_inputs, compact_kinds=compact_kinds),
        hidden=hidden_label,
        max_depth=max_depth,
        max_children=max_children,
    )
    return "\n" + "\n".join(lines)
