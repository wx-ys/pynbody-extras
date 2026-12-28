"""The import direction across the whole package, as a test.

``calculate`` has its own, stricter order (``test_layering_contract.py``).
This file covers the scientific packages, SQL adapters, ORM, Database and
package root so "may A import B?" has one answer
for the whole repository.

The declaration below orders layers from low to high.

Notes a reader will want:

- **``root`` is low, not high.**  ``pynbodyext/__init__.py`` exports the logger and three lazy public handles
  (and hosts the compiled ``_native`` module), and ``gravity`` and
  ``bins`` reach into it for the extension — so it belongs underneath them.  The
  calculation package exposes its own public API from its __init__.
- **``imaging`` and ``plot`` sit below ``calculate``.**  Measured images and
  numerical kernels can be used independently of drawing. Neither package
  can import calculators at runtime.
- **Imports inside a layer** may form cycles through deferred calls. The
  explicit startup graph must remain acyclic even within a layer.
- **Function-local imports are still imports.**  Reaching upward "only when called"
  is how the layers got tangled in the first place.  If a lower layer needs an
  upper one, move the module down (that is why ``plot`` sits below ``calculate``) or
  register a hook the way ``calculate/interfaces.py`` does.

Only the database and study exports and ADR-056's display adapter may reach up.
"""

from __future__ import annotations

import pathlib
from functools import cache
from graphlib import TopologicalSorter

from import_graph import LAZY_EXPORTS, cyclic_components, runtime_importers, runtime_imports

import pynbodyext

# Ordered by dependency. The package itself and its non-public helpers
# have explicit entries so an unknown subsystem never inherits the root layer.
_LAYERS = {
    "pynbodyext.log": "log",
    "pynbodyext": "root",
    "pynbodyext._disclosure": "root",
    "pynbodyext._wiring": "root",
    "pynbodyext._assembly": "root",
    "pynbodyext._routes": "root",
    "pynbodyext._mypy_plugin": "root",
    "pynbodyext._native": "root",
    "pynbodyext.util": "util",
    "pynbodyext.kernels": "kernels",
    "pynbodyext.snapshots": "snapshots",
    "pynbodyext.products": "products",
    "pynbodyext.imaging": "imaging",
    "pynbodyext.plot": "plot",
    "pynbodyext.gravity": "gravity",
    "pynbodyext._sublink_io": "sublink",
    "pynbodyext.sublink": "sublink",
    "pynbodyext.calculate": "calculate",
    "pynbodyext.filters": "filters",
    "pynbodyext.analysis": "analysis",
    "pynbodyext.extensions": "extensions",
    "pynbodyext.properties": "properties",
    "pynbodyext.transforms": "transforms",
    "pynbodyext.sql": "sql",
    "pynbodyext.orm": "orm",
    "pynbodyext.database": "database",
    "pynbodyext.viz": "viz",
}
_ORDER = tuple(dict.fromkeys(_LAYERS.values()))


def _layer_of(module: str) -> str | None:
    return _LAYERS.get(".".join(module.split(".")[:2]))


@cache
def _package_graph(eager_only: bool) -> dict[str, list[str]]:
    """Scan the checkout once per mode. Temporary scanner examples stay uncached."""
    package = pathlib.Path(pynbodyext.__file__).parent
    return runtime_importers(package, package_root=package.parent, eager_only=eager_only)


def _importers(*, eager_only: bool = False) -> dict[str, list[str]]:
    return {name: targets.copy() for name, targets in _package_graph(eager_only).items()}


def test_every_import_in_the_package_points_downwards() -> None:
    violations: list[str] = []
    for importer, modules in _importers().items():
        source = _layer_of(importer)
        if source is None:
            continue
        for module in modules:
            target = _layer_of(module)
            if target is None or target == source:
                continue  # outside the package, or inside this layer
            # ADR-020 and ADR-021 permit these lazy public exports.
            if importer == "pynbodyext" and module in LAZY_EXPORTS.values():
                continue
            if (importer, module) == ("pynbodyext.imaging._display", "pynbodyext.plot._adapters"):
                assert module not in _package_graph(True)[importer]
                continue
            if _ORDER.index(target) > _ORDER.index(source):
                violations.append(f"{importer} ({source}) -> {module} ({target})")

    assert violations == []


def test_scientific_providers_depend_on_host_contracts_and_shared_helpers():
    prefix = "pynbodyext.extensions."
    for source, targets in _importers().items():
        if not source.startswith(prefix):
            continue
        own = source.rpartition(".")[0]
        for target in targets:
            if target.startswith(prefix):
                assert target == own or target.startswith((own + ".", prefix + "_shared.")) or target == prefix + "_shared", (source, target)
            assert target not in {
                "pynbodyext.calculate",
                "pynbodyext.calculate.runtime.engine",
                "pynbodyext.calculate.bins.executor",
                "pynbodyext.calculate.nodes.recipes",
            }, (source, target)


def test_kernels_do_not_depend_on_hosts_or_services():
    for source, targets in _importers().items():
        if _layer_of(source) == "kernels":
            for target in targets:
                if target.startswith("pynbodyext."):
                    assert _layer_of(target) in {"kernels", "util", "root", "log"}, (source, target)


def test_images_cannot_import_calculators_at_runtime():
    for source, imports in _importers().items():
        if _layer_of(source) in {"plot", "imaging"}:
            for target in imports:
                assert _layer_of(target) != "calculate", (source, target)


def test_imaging_delegates_all_matplotlib_calls_to_plot():
    for source, imports in _importers().items():
        if _layer_of(source) == "imaging":
            assert not any(module.partition(".")[0] == "matplotlib" for module in imports), source


def test_every_module_belongs_to_a_declared_layer() -> None:
    """A new subsystem must be placed in the order deliberately, not by default."""
    unclassified = sorted(module for module in _importers() if _layer_of(module) is None)
    assert unclassified == [], "add these to _LAYERS (and to the order) on purpose"


def test_the_layers_are_the_ones_the_rule_names() -> None:
    """A renamed or new top-level name must be added to ``_ORDER`` deliberately."""
    package = pathlib.Path(pynbodyext.__file__).parent
    present = {
        path.stem if path.is_file() else path.name
        for path in package.iterdir()
        if (path.is_file() and path.suffix == ".py" and path.name != "__init__.py")
        or (path.is_dir() and not path.name.startswith(".") and path.name != "__pycache__")
    }
    unmapped = sorted(str(name) for name in present if _layer_of(f"pynbodyext.{name}") is None)
    assert unmapped == [], "add these to _LAYERS, and to the order, on purpose"
    layers = {_layer_of(f"pynbodyext.{name}") for name in present} | {"root"}  # + __init__.py
    assert layers == set(_ORDER)


def test_the_scan_actually_looked_at_something() -> None:
    """A scan that finds nothing must not be a scan that looks at nothing."""
    importers = _importers()
    edges = sum(len(modules) for modules in importers.values())
    assert len(importers) > 80, f"only {len(importers)} modules scanned"
    assert edges > 200, f"only {edges} imports collected"


def test_the_scanner_resolves_relative_and_absolute_imports(tmp_path: pathlib.Path) -> None:
    """The one self-test for ``tests/import_graph.py``, used by three test files."""
    package_root = tmp_path
    sample = tmp_path / "pkg" / "a" / "b" / "sample.py"
    sample.parent.mkdir(parents=True)
    sample.write_text(
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from pkg.hidden import Deferred\n"
        "from pkg.other import Absolute\n"
        "from .sibling import OneDot\n"
        "from ...top import ThreeDots\n"
        "def inside():\n"
        "    from pkg.local import AlsoSeen\n",
        encoding="utf-8",
    )
    from import_graph import module_name, package_name

    assert module_name(sample, package_root) == "pkg.a.b.sample"
    assert package_name(sample, package_root) == "pkg.a.b"

    found = runtime_imports(sample, package_name(sample, package_root))
    # standard-library imports are collected too; the deferred one is not
    assert found == ["__future__", "typing", "pkg.other", "pkg.a.b.sibling", "pkg.top", "pkg.local"]

    # and an __init__.py is its own package, not one level up
    init = tmp_path / "pkg" / "a" / "__init__.py"
    init.write_text("from .b import something\n", encoding="utf-8")
    assert module_name(init, package_root) == "pkg.a"
    assert package_name(init, package_root) == "pkg.a"
    assert runtime_imports(init, package_name(init, package_root)) == ["pkg.a.b"]


def test_runtime_and_startup_scans_follow_executable_branches(tmp_path):
    path = tmp_path / "sample.py"
    path.write_text(
        """from typing import TYPE_CHECKING
import typing
if TYPE_CHECKING:
    import type_only
else:
    import actual
if not typing.TYPE_CHECKING:
    import on_startup
else:
    import also_type_only
if ENABLE_TYPE_CHECKING_PLUGIN:
    import plugin
try:
    import preferred
except ImportError:
    import fallback
finally:
    import cleanup
class Provider:
    import class_body
    async def fetch(self):
        import deferred
""",
        encoding="utf-8",
    )
    startup = ["typing", "typing", "actual", "on_startup", "plugin", "preferred", "fallback", "cleanup", "class_body"]
    assert runtime_imports(path, "") == [*startup, "deferred"]
    assert runtime_imports(path, "", eager_only=True) == startup


def test_from_imports_distinguish_a_child_module_from_a_reexport(tmp_path):
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "child.py").touch()
    (package / "public_value.py").touch()
    (package / "other").mkdir()
    (package / "other" / "__init__.py").touch()
    (package / "user.py").write_text(
        "from . import child as local\nfrom pkg import other, Public_Value\n", encoding="utf-8"
    )
    imports = runtime_importers(package, package_root=tmp_path)
    assert imports["pkg.user"] == ["pkg.child", "pkg.other", "pkg"]


def test_root_does_not_implicitly_admit_an_undeclared_subsystem():
    assert _layer_of("pynbodyext.unreviewed.child") is None
    assert _layer_of("pynbodyext._native") == "root"


def test_eager_python_imports_are_acyclic_and_root_exports_stay_lazy():
    eager = _importers(eager_only=True)
    graph = {name: set(imports).intersection(eager) for name, imports in eager.items()}
    assert graph["pynbodyext"] == {"pynbodyext.log"}
    assert set(_importers()["pynbodyext"]).intersection(eager) == {"pynbodyext.log", *LAZY_EXPORTS.values()}
    # CycleError reports the actual dependency path, including same-layer edges.
    TopologicalSorter(graph).prepare()


def test_lazy_root_names_cannot_hide_an_upward_import(tmp_path):
    path = tmp_path / "consumer.py"
    path.write_text("from pynbodyext import Database as DB, StudyTable, logger, _native\n", encoding="utf-8")
    assert runtime_imports(path, "") == [
        "pynbodyext.database",
        "pynbodyext.calculate.study.table",
        "pynbodyext",
        "pynbodyext._native",
    ]


def test_cycles_are_mutually_reachable_not_just_downstream():
    graph = {"a": ["b", "sys"], "b": ["a", "c"], "c": ["d"], "d": ["c"], "e": ["a"], "f": ["f"]}
    assert cyclic_components(graph) == [("a", "b"), ("c", "d"), ("f",)]


def test_deferred_cycles_do_not_spread():
    # Only edges on a cycle belong here. Pin their direction as well as the
    # participants, so a new shortcut inside an existing group needs review.
    # Remove the corresponding entries in the commit that breaks a cycle.
    known = {
        "calculate.nodes.": {
            "base": "declarative mixins",
            "declarative": "base",
            "expr": "base properties",
            "filters": "runtime_base",
            "mixins": "base expr filters recipes",
            "properties": "expr runtime_base",
            "recipes": "base",
            "runtime_base": "base",
        },
        # ADR-056. The explicit display adapter is the sole upward edge.
        "": {
            "imaging._display": "imaging.image.ops imaging.image.smooth plot._adapters",
            "imaging.image._arrays": "imaging.image.data",
            "imaging.image.adaptive": "imaging.image._arrays imaging.image.data imaging.image.ops",
            "imaging.image.data": "imaging._display imaging.image._arrays imaging.image.ops",
            "imaging.image.noise": "imaging.image._arrays imaging.image.ops",
            "imaging.image.ops": (
                "imaging._display imaging.image._arrays imaging.image.adaptive imaging.image.noise "
                "imaging.image.psf imaging.image.smooth"
            ),
            "imaging.image.psf": "imaging.image._arrays imaging.image.ops",
            "imaging.image.smooth": "imaging.image._arrays imaging.image.ops",
            "plot._adapters": "plot.image.cmaps plot.image.compose plot.image.display",
            "plot.image.cmaps": "imaging.image.smooth",
            "plot.image.compose": (
                "imaging.image._arrays imaging.image.ops imaging.image.smooth plot.image.cmaps plot.image.display"
            ),
            "plot.image.display": "imaging._display imaging.image._arrays plot.image.cmaps",
        },
    }
    inventory = {
        (f"pynbodyext.{prefix}{source}", f"pynbodyext.{prefix}{target}")
        for prefix, imports in known.items()
        for source, targets in imports.items()
        for target in targets.split()
    }
    graph = _importers()
    current = {
        (source, target)
        for group in cyclic_components(graph)
        for source in group
        for target in graph[source]
        if target in group
    }
    assert current == inventory, "Remove stale edges after a cleanup. New cyclic imports need review."


def test_database_delegates_process_local_bindings_to_the_repository():
    """Only the repository owns its store/loader dictionaries (ADR-009/010)."""
    import ast

    package = pathlib.Path(pynbodyext.__file__).parent
    leaks = []
    for path in (package / "database").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr in {"_stores", "_loaders"}:
                leaks.append((path.name, node.lineno, node.attr))
    assert not leaks, f"Bind through the repository instead of editing its registries: {leaks}"


def test_optional_dependencies_stay_at_their_boundaries():
    """ADR-019. Full CI has the extras installed, so misplaced imports can pass unnoticed."""
    eager = _importers(eager_only=True)
    violations = []
    for source, imports in _importers().items():
        for target in set(imports):
            dependency = target.partition(".")[0]
            if dependency in {"pandas", "powerbin"}:
                allowed = target not in eager[source]
            elif dependency in {"psycopg", "psycopg2"}:
                allowed = _layer_of(source) == "sql" and target not in eager[source]
            elif dependency == "sqlite3" or target.startswith("sqlalchemy.dialects"):
                allowed = _layer_of(source) == "sql"
            elif dependency == "sqlalchemy":
                allowed = _layer_of(source) in {"sql", "orm", "database"}
            else:
                continue
            if not allowed:
                violations.append(f"{source} -> {target}")
    assert not violations, f"Unexpected optional imports: {sorted(violations)}"


def test_sql_dialect_policy_and_driver_calls_stay_in_sql():
    import ast

    package = pathlib.Path(pynbodyext.__file__).parent
    leaks = []
    for area in ("orm", "database"):
        for path in (package / area).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Attribute) and node.attr in {
                    "exec_driver_sql",
                    "driver_connection",
                    "dialect",
                    "with_variant",
                    "on_conflict_do_nothing",
                }:
                    leaks.append((path.name, node.lineno, node.attr))
    assert not leaks, f"Move dialect-specific behavior to pynbodyext.sql: {leaks}"

def test_private_edges_include_aliases_and_local_imports():
    from import_graph import private_edges

    edges = private_edges("pynbodyext.analysis", """
from ..kernels.example import _grid as alias
from .own import _local
import pynbodyext.util.arrays as data
from pynbodyext.calculate import _cache
from pynbodyext.util._integers import is_integer
from pynbodyext.kernels._internal import public
if TYPE_CHECKING:
    from ..kernels.example import _annotation
def observe():
    from ..calculate.study.table import _finite_number
    return data._boundary_values()
""")
    assert edges == {
        "pynbodyext.kernels.example._grid",
        "pynbodyext.util.arrays._boundary_values",
        "pynbodyext.calculate._cache",
        "pynbodyext.calculate.study.table._finite_number",
        "pynbodyext.kernels._internal.public",
    }


def test_detached_history_needs_no_private_study_imports():
    from import_graph import private_edges

    root = pathlib.Path(pynbodyext.__file__).parent
    for path in (root / "analysis" / "histories").glob("*.py"):
        edges = private_edges("pynbodyext.analysis.histories", path.read_bytes())
        assert not {name for name in edges if name.startswith("pynbodyext.calculate.study.")}, path
