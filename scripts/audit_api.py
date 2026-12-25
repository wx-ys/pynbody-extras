"""Build the package-wide API inventory in a fresh, full development environment."""

from __future__ import annotations

import argparse
import ast
import csv
import inspect
import io
import re
import sys
from collections import Counter, defaultdict
from dataclasses import is_dataclass
from enum import Enum
from functools import cached_property
from importlib import import_module
from pathlib import Path
from typing import Any, get_origin

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs/agent"
COLUMNS = (
    "definition",
    "visibility",
    "role",
    "exports",
    "source",
    "implemented_by",
    "parameters",
    "attributes",
    "sections",
    "documentation",
    "summary",
)
ROOT_NAMES = ("logger", "__version__", "disclose", "Database", "StudyTable")
DEFINITIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
PROTOCOLS = {"__call__", "__getitem__", "__iter__", "__enter__", "__exit__"}


def role_of(obj):
    """Classify source objects by protocol, leaving generic records uncommitted."""
    from pynbodyext import calculate as c

    if not inspect.isclass(obj):
        return "function"
    if inspect.isabstract(obj) or obj.__name__.endswith("Base") or getattr(obj, "_is_protocol", False):
        return "interface"
    for typ, role in (
        (c.Pipeline, "pipeline"),
        (c.FilterBase, "filter"),
        (c.TransformBase, "transform"),
        (c.PostprocessorBase, "postprocessor"),
        (c.Post, "post"),
        (c.PropertyBase, "measurement"),
        (c.CalculatorBase, "calculator"),
        (c.Measurement, "result"),
        (c.Result, "result"),
        (Enum, "enum"),
        (Exception, "exception"),
    ):
        if typ in obj.__mro__:
            return role
    if obj.__name__.endswith(("Options", "Config", "Spec")):
        return "configuration"
    if obj.__name__.endswith("Result"):
        return "result"
    return "record" if is_dataclass(obj) else "class"


def parameters(obj):
    """Use live signatures for inherited fields. Do not serialize default reprs."""
    try:
        params = inspect.signature(obj).parameters
    except (ValueError, TypeError):
        return "?"
    return " ".join(p for p in params if p not in {"self", "cls"})


def evidence(node):
    """Count authored docstrings only, excluding inherited and generated text."""
    doc = ast.get_docstring(node) or ""
    headings = re.findall(r"^([A-Za-z][A-Za-z ]*)\n-{3,}$", doc, re.MULTILINE)
    quality = "missing" if not doc else "one-line" if "\n" not in doc else "multi-line"
    return "|".join(headings), quality, doc.partition("\n")[0].strip()


def source_index():
    paths: dict[str, str] = {}
    nodes: dict[str, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for path in sorted((ROOT / "pynbodyext").rglob("*.py")):
        rel = path.relative_to(ROOT)
        mod = ".".join(rel.with_suffix("").parts).removesuffix(".__init__")
        paths[mod] = rel.as_posix()
        tree = ast.parse(path.read_bytes(), filename=paths[mod])
        nodes[mod] = tree
        for node in tree.body:
            if isinstance(node, DEFINITIONS):
                name = f"{mod}.{node.name}"
                nodes[name] = node
                if isinstance(node, ast.ClassDef):
                    for member in node.body:
                        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            key = f"{name}.{member.name}"
                            if not any(
                                isinstance(d, ast.Attribute) and d.attr in {"setter", "deleter"}
                                for d in member.decorator_list
                            ):
                                nodes[key] = member
    return paths, nodes


def source_module(obj):
    """Find the source owner even when the Python pickle name is a historical alias."""
    if isinstance(obj, type) and (source := vars(obj).get("__source_module__")):
        return source
    name = getattr(obj, "__module__", None)
    return getattr(sys.modules.get(name), "__name__", name)


def member_records(obj, paths, nodes, seen):
    # Include public methods inherited from package-private mixins once per owner.
    for base in obj.__mro__:
        if source_module(base) not in paths:
            continue
        owner = f"{source_module(base)}.{base.__qualname__}"
        for name, raw in vars(base).items():
            member = f"{owner}.{name}"
            if (name.startswith("_") and name not in PROTOCOLS) or member in seen:
                continue
            descriptor = isinstance(raw, (property, cached_property))
            method = raw.fget if isinstance(raw, property) else getattr(raw, "__func__", raw)
            alias = ""
            if member not in nodes:
                # Some public descriptors wrap private getters, others alias class methods.
                if not inspect.isfunction(method):
                    continue
                alias = f"{source_module(method)}.{method.__qualname__}"
                if alias not in nodes:
                    continue
            params = "" if descriptor else parameters(method)
            seen.add(member)
            yield (member, "member", "property" if descriptor else "method", source_module(base), params, alias)


def _local_definitions(module, source, objects, exports):
    """Record local definitions and opt-in declarations outside explicit export lists."""
    mod = module.__name__
    for node in source.body:
        if not isinstance(node, DEFINITIONS) or node.name.startswith("_"):
            continue
        key = f"{mod}.{node.name}"
        obj = vars(module).get(node.name)
        if source_module(obj) == mod and getattr(obj, "__qualname__", None) == node.name:
            objects[key] = obj
            # Explicit docstring opt-in for a standalone public module.
            # An authored __all__ always takes precedence over implicit exports.
            if "__all__" not in vars(module) and "Discovery" in evidence(node)[0].split("|"):
                exports[key].add(key)


def load_compatibility_modules(paths, nodes):
    """Make historical Python identities available in both release passes."""
    # Publish each historical route once under its actual owner, even in a
    # source-only checkout without type stubs.
    redirects = {
        mod
        for mod in paths
        if any(isinstance(n, ast.ImportFrom) and n.module == "pynbodyext.util._module_aliases"
               and any(a.name == "forward" for a in n.names) for n in nodes[mod].body)
    }
    for mod in sorted(redirects):
        import_module(mod)
    return redirects


def audit():
    from pynbodyext.calculate.bins.science import _factories

    _factories()  # Include the lazily installed static methods.
    paths, nodes = source_index()
    redirects = load_compatibility_modules(paths, nodes)
    exports: dict[str, set[str]] = defaultdict(set)
    objects: dict[str, Any] = {}
    rows: dict[str, dict[str, str]] = {}

    def add(key, visibility, role, module, params="", implementation=""):
        original = implementation or key
        doc = evidence(nodes[original]) if original in nodes else ("", "n/a", "")
        routes = " ".join(sorted(exports.get(key, ())))
        attributes = []
        definition = nodes.get(key)
        if isinstance(definition, ast.ClassDef):
            for field in definition.body:
                if (
                    isinstance(field, ast.AnnAssign)
                    and isinstance(field.target, ast.Name)
                    and not field.target.id.startswith("_")
                ):
                    attributes.append(field.target.id)
        row = (key, visibility, role, routes, paths[module], implementation, params, " ".join(attributes), *doc)
        rows[key] = dict(zip(COLUMNS, row, strict=True))

    for mod in paths:
        add(mod, "private" if "._" in mod else "source", "module", mod)
        if mod in redirects or "._" in mod:
            continue
        module = import_module(mod)
        if module.__name__ != mod:
            # Flat import shims have no declarations of their own.
            continue
        names = ROOT_NAMES if mod == "pynbodyext" else tuple(vars(module).get("__all__", ()))
        for name in names:
            obj = getattr(module, name)
            route = f"{mod}.{name}"
            if inspect.ismodule(obj):
                key = obj.__name__
            elif (inspect.isclass(obj) or inspect.isroutine(obj)) and source_module(obj) in paths:
                key = f"{source_module(obj)}.{obj.__qualname__}"
                objects[key] = obj
            else:
                # Do not conflate unrelated values by Python's interning of bools or strings.
                key = route
                exports[key].add(route)
                add(key, "export", "type-alias" if get_origin(obj) or inspect.isclass(obj) else "value", mod)
                continue
            exports[key].add(route)
            # Keep the original typed import route alongside its new domain path.
            if legacy := vars(module).get("__legacy_module__"):
                exports[key].add(f"{legacy}.{name}")
        _local_definitions(module, nodes[mod], objects, exports)
        # Explicit re-exports outside __all__ retain their original bookmarks.
        if mod.startswith("pynbodyext.properties."):
            for node in nodes[mod].body:
                if not isinstance(node, ast.ImportFrom) or not (node.module or "").startswith("pynbodyext.extensions."):
                    continue
                for alias in node.names:
                    if alias.name.startswith("_") or alias.asname != alias.name or alias.name in names:
                        continue
                    obj = getattr(module, alias.name)
                    if inspect.isfunction(obj):
                        key = f"{source_module(obj)}.{obj.__qualname__}"
                        objects[key] = obj
        # Some historical bin helpers now share a registration-free numerical
        # implementation. Include the definitions visible through a public module.
        if mod.startswith("pynbodyext.calculate.bins."):
            for name, obj in vars(module).items():
                if name.startswith("_") or not inspect.isfunction(obj):
                    continue
                owner = source_module(obj)
                key = f"{owner}.{obj.__qualname__}"
                if owner == f"pynbodyext.calculate.bins._measurements._{mod.rpartition('.')[2]}" and key in nodes:
                    objects[key] = obj

    for mod in paths.keys() & exports.keys():
        add(mod, "export", "module", mod)
    seen: set[str] = set()
    for key, obj in objects.items():
        owner = source_module(obj)
        if key not in nodes:
            raise ValueError(f"Unresolved source definition {key}")
        exposure = "export" if exports[key] else "unlisted" if "._" in owner or hasattr(sys.modules[owner], "__all__") else "candidate"
        add(key, exposure, role_of(obj), owner, parameters(obj))
        if not inspect.isclass(obj):
            continue
        for record in member_records(obj, paths, nodes, seen):
            add(*record)
    return [rows[key] for key in sorted(rows)]


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def report(rows, chinese):
    aliases = defaultdict(set)
    by_area, by_role = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["documentation"] == "n/a" or row["role"] == "module":
            continue
        area = row["source"].split("/")[1].removesuffix(".py")
        by_area[area].append(row)
        by_role[row["role"]].append(row)
        for path in row["exports"].split():
            aliases[path.rsplit(".", 1)[1]].add(row["definition"])

    def counts(group):
        docs = Counter(row["documentation"] for row in group)
        sections = Counter(section for row in group for section in row["sections"].split("|"))
        return [
            len(group),
            sum(bool(row["exports"]) for row in group),
            docs["missing"],
            docs["one-line"],
            *(sections[s] for s in ("Parameters", "Returns", "Attributes", "Notes", "Examples")),
        ]

    def table(groups, heading):
        header = ["合计", "显式导出", "无文档", "单行"] if chinese else ["Total", "Exported", "Missing", "One line"]
        yield "| " + " | ".join([heading, *header, "Parameters", "Returns", "Attributes", "Notes", "Examples"]) + " |"
        yield "|" + "---|" * 10
        for name, group in sorted(groups.items()):
            yield f"| `{name}` | " + " | ".join(map(str, counts(group))) + " |"
        yield "| **Σ** | " + " | ".join(map(str, counts(sum(groups.values(), [])))) + " |"

    vis = Counter(row["visibility"] for row in rows)
    scopes = Counter(row["role"] for row in rows)
    paths = sum(len(r["exports"].split()) for r in rows)
    counts_line = f"{scopes['module']} modules · {paths} export paths · {vis['export']} export records · {vis['candidate']} candidates · {vis['unlisted']} unlisted · {vis['member']} members"
    if chinese:
        counts_line = f"{scopes['module']} 个模块 · {paths} 条导出路径 · {vis['export']} 条导出记录 · {vis['candidate']} 个候选定义 · {vis['unlisted']} 个未列出定义 · {vis['member']} 个成员"
    yield counts_line
    yield ""
    explicit = [r for r in rows if r["exports"] and r["role"] != "module" and r["documentation"] != "n/a"]
    yield from table(
        {
            "export": explicit,
            "candidate": [r for r in rows if r["visibility"] == "candidate"],
            "unlisted": [r for r in rows if r["visibility"] == "unlisted"],
            "member": [r for r in rows if r["visibility"] == "member"],
        },
        "范围" if chinese else "Scope",
    )
    yield ""
    yield from table(by_area, "源码所属区域" if chinese else "Source area")
    yield ""
    yield from table(by_role, "角色" if chinese else "Role")
    yield ""
    yield "### 同名但定义不同的导出" if chinese else "### Distinct definitions with a shared export name"
    yield ""
    for _, definitions in sorted(aliases.items()):
        if len(definitions) > 1:
            yield "- " + " · ".join(f"`{key}`" for key in sorted(definitions))
    yield ""
    yield "### 与子模块同路径的函数" if chinese else "### Functions sharing a path with a submodule"
    yield ""
    modules = {row["definition"] for row in rows if row["role"] == "module"}
    for row in rows:
        if row["role"] == "function":
            for name in sorted(modules.intersection(row["exports"].split())):
                yield f"- `{name}` → `{row['definition']}`"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    rows = audit()
    outputs = {TARGET / "inventory.csv": csv_text(rows)}
    start, end = "<!-- api-audit -->", "<!-- /api-audit -->"
    for chinese, name in ((False, "audit.md"), (True, "audit.zh-CN.md")):
        path = TARGET / name
        before, rest = path.read_text(encoding="utf-8").split(start)
        _, after = rest.split(end)
        outputs[path] = before + start + "\n\n" + "\n".join(report(rows, chinese)) + "\n\n" + end + after
    for path, content in outputs.items():
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Stale {path.name}. Run python scripts/audit_api.py")
        else:
            path.write_text(content, encoding="utf-8", newline="\n")
    print(f"{len(rows)} inventory records")


if __name__ == "__main__":
    main()
