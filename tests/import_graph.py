"""Read a package's run-time import edges, for the boundary tests.

Shared by ``test_layering_contract.py`` (import direction inside the calculator
core), ``test_image_boundary_contract.py`` (the image layer's boundary) and
``test_package_layers_contract.py`` (the package-wide order).  All three need
the same things: the absolute module an ``ImportFrom`` names — relative imports
included, because that is how a lower layer would reach upward — whether a block
is ``TYPE_CHECKING``-only, and a walk over a file that collects the run-time ones.

Resolving a relative import needs the *absolute* dotted package of the file, so
every helper here takes the directory that holds the package rather than trusting
a relative path: ``from .nodes.base import X`` in ``calculate/nodes/base.py``
must come out as ``pynbodyext.calculate.nodes.base``, not ``nodes.base``.

Import-light on purpose: only the standard library, so the tests that use it stay
quick.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection

#: The package the helpers below resolve names against.
PACKAGE = "pynbodyext"

# ADR-020, ADR-021 and ADR-060. A lazy name invokes the package __getattr__.
LAZY_EXPORTS = {
    "pynbodyext.disclose": "pynbodyext._disclosure",
    "pynbodyext.Database": "pynbodyext.database",
    "pynbodyext.StudyTable": "pynbodyext.calculate.study.table",
}


def module_name(path: Path, root: Path) -> str:
    """The dotted module name of *path*, where *root* holds the package.

    ``module_name(…/pynbodyext/calculate/display.py, repo)`` is
    ``"pynbodyext.calculate.display"``; an ``__init__.py`` names its package.
    """
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def package_name(path: Path, root: Path) -> str:
    """The dotted package *path* lives in — what its relative imports resolve against.

    For a module it is the containing package; for an ``__init__.py`` it is the
    package itself, because ``from . import x`` inside ``a/__init__.py`` means
    ``a.x``.
    """
    name = module_name(path, root)
    if path.name == "__init__.py":
        return name
    return name.rsplit(".", 1)[0] if "." in name else name


def resolved_module(node: ast.ImportFrom, package: str) -> str:
    """The dotted module an ``ImportFrom`` names, relative imports included.

    *package* is the absolute dotted package that contains the importing file: one
    leading dot means "inside it", two mean "inside its parent", and so on.
    """
    if node.level == 0:
        return node.module or ""
    parts = package.split(".")
    base = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
    return ".".join([*base, node.module] if node.module else base)


def _type_guard(test: ast.expr) -> bool | None:
    """Known truth at runtime. For unknown expressions inspect both branches."""
    match test:
        case ast.Name(id="TYPE_CHECKING") | ast.Attribute(value=ast.Name(id="typing"), attr="TYPE_CHECKING"):
            return False
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            value = _type_guard(operand)
            return None if value is None else not value
        case _:
            return None


def runtime_imports(
    path: Path, package: str, *, eager_only: bool = False, modules: Collection[str] | None = None
) -> list[str]:
    """Scan executable branches, including class bodies and exception handlers."""
    found: list[str] = []
    # Resolve names case-sensitively even on Windows (Database vs database.py).
    if modules is None:
        top = path.parents[package.count(".")]
        modules = _sources(top, top.parent).keys() if package else ()

    def target(base: str, name: str) -> str:
        """Resolve named submodules locally, leaving ordinary attributes on their owner."""
        child = f"{base}.{name}"
        if child in LAZY_EXPORTS:
            return LAZY_EXPORTS[child]
        if child == "pynbodyext._native":
            return child  # Compiled leaf, even on a machine without the extension.
        return child if child in modules else base

    def visit(node: ast.AST) -> None:
        if eager_only and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(node, ast.If):
            truth = _type_guard(node.test)
            if truth is not None:
                for statement in node.body if truth else node.orelse:
                    visit(statement)
                return
        if isinstance(node, ast.ImportFrom):
            base = resolved_module(node, package)
            found.extend(dict.fromkeys(target(base, alias.name) for alias in node.names))
        elif isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        else:
            for child_node in ast.iter_child_nodes(node):
                visit(child_node)

    visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
    return found


def _sources(top: Path, package_root: Path) -> dict[str, Path]:
    return {module_name(path, package_root): path for path in sorted(top.rglob("*.py"))}


def runtime_importers(root: Path, *, package_root: Path, eager_only: bool = False) -> dict[str, list[str]]:
    """Map each source under root to its imports, resolving children across the package."""
    parts = root.relative_to(package_root).parts
    top = package_root / parts[0] if parts else root
    sources = _sources(top, package_root)
    return {
        name: runtime_imports(path, package_name(path, package_root), eager_only=eager_only, modules=sources.keys())
        for name, path in sources.items()
        if path.is_relative_to(root)
    }


def cyclic_components(imports: dict[str, list[str]]) -> list[tuple[str, ...]]:
    """Group mutually reachable modules, ignoring external edges and acyclic singletons."""
    # For this small graph an iterative walk per source avoids recursion and
    # also distinguishes a self-import from an isolated vertex.
    reachable = {}
    for source, targets in imports.items():
        seen: set[str] = set()
        pending = targets.copy()
        while pending:
            target = pending.pop()
            if target in imports and target not in seen:
                seen.add(target)
                pending.extend(imports[target])
        reachable[source] = seen

    groups = {
        tuple(sorted(target for target in targets if source in reachable[target]))
        for source, targets in reachable.items()
        if source in targets
    }
    return sorted(groups)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Print the package import graph as a JSON adjacency list.")
    parser.add_argument("--eager", action="store_true", help="Exclude function-local imports")
    parser.add_argument("--cycles", action="store_true", help="List cyclic groups within the package")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    edges = runtime_importers(repo / PACKAGE, package_root=repo, eager_only=args.eager)
    if args.cycles:
        print(json.dumps(cyclic_components(edges), indent=2))
    else:
        print(json.dumps({source: sorted(set(targets)) for source, targets in edges.items()}, indent=2))
