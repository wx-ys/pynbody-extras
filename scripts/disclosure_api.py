"""Build serializable API references from the audited inventory in the full development environment."""

from __future__ import annotations

import ast
import csv
import dataclasses
import inspect
from enum import Enum
from importlib import import_module
from typing import Any

from scripts.audit_api import GRAPH, TARGET, source_index, source_module
from scripts.disclosure_docs import diagnostics, parse, validate

_NONCALLABLE = {"module", "property", "value", "type-alias"}


def _sections(doc: str) -> dict[str, str]:
    """Keep the summary in its own field and retain the prose before the first heading."""
    return parse(doc)[0]


class _Symbol(str):
    """A symbolic default that inspect.Signature should display without quotes."""

    def __repr__(self) -> str:
        return str(self)


def _symbol(value: Any, obj: Any) -> str:
    """Display names for functions, sentinels and registries without arbitrary object reprs."""
    if value is Ellipsis:
        return "..."
    if value is dataclasses.MISSING:
        return "dataclasses.MISSING"
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    if inspect.isfunction(value) or inspect.isclass(value):
        return f"{value.__module__}.{value.__qualname__}"
    module = inspect.getmodule(obj)
    if module is not None:
        for name, item in sorted(vars(module).items()):
            if item is value:
                return name
    return "<default>"


def _default(value: Any, obj: Any) -> Any:
    """Pass safe literals to inspect and use explicit labels for other defaults."""
    if value is inspect.Parameter.empty or value is None or type(value) in (str, int, float, bool, bytes):
        return value
    if type(value) is tuple:
        return tuple(_default(item, obj) for item in value)
    return _Symbol(_symbol(value, obj))


def _signature(obj: Any, receiver: bool, names: str) -> tuple[str, list[str]]:
    """Show the bound call with effective positional and keyword boundaries, without annotations."""
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return "?", [] if names == "?" else names.split()
    params = list(signature.parameters.values())
    if (
        receiver
        and params
        and params[0].kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ):
        # Declarative calculators also bind a generated method whose receiver is named "instance".
        params.pop(0)
    factories = set()
    if dataclasses.is_dataclass(obj):
        factories = {
            field.name for field in dataclasses.fields(obj) if field.default_factory is not dataclasses.MISSING
        }
    visible = []
    for param in params:
        default = _Symbol("<factory>") if param.name in factories else _default(param.default, obj)
        visible.append(param.replace(annotation=param.empty, default=default))
    clean = signature.replace(parameters=visible, return_annotation=signature.empty)
    return str(clean), list(clean.parameters)


def _member_aliases(cls: type, paths: list[str], records: dict[str, dict]) -> None:
    """Follow Python lookup order, including overrides and private implementation mixins."""
    seen = set()
    for base in cls.__mro__:
        owner = f"{source_module(base)}.{base.__qualname__}"
        for name in vars(base):
            if name in seen:
                continue
            seen.add(name)
            record = records.get(f"{owner}.{name}")
            if record is not None and record["visibility"] == "member":
                record["aliases"].extend(f"{path}.{name}" for path in paths)


def _member_annotations(node: ast.AST | None, params: list[str]) -> dict[str, str]:
    """Preserve source annotations for the bound call without resolving type names."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {}
    args = node.args
    annotations = {
        arg.arg: ast.unparse(arg.annotation)
        for arg in (*args.posonlyargs, *args.args, args.vararg, *args.kwonlyargs, args.kwarg)
        if arg is not None and arg.arg in params and arg.annotation is not None
    }
    if node.returns is not None:
        annotations["return"] = ast.unparse(node.returns)
    return annotations


def api_records(*, rows=None, issues=None) -> dict[str, dict]:
    """Collect source text and call signatures once, leaving no live objects for the reader."""
    from pynbodyext.calculate.bins.science import query_factories

    query_factories()  # Inspect the same query namespace as the release inventory.
    if rows is None:
        with (TARGET / "inventory.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    paths, nodes = source_index()
    records: dict[str, dict] = {}
    classes = []
    for row in rows:
        key = row["definition"]
        source = row["implemented_by"] or key
        doc = ast.get_docstring(nodes[source]) if source in nodes else ""
        aliases = row["exports"].split()
        signature = ""
        params: list[str] = []
        if row["role"] not in _NONCALLABLE:
            owner, _, name = key.rpartition(".")
            receiver = False
            if row["visibility"] == "member":
                module, _, cls = owner.rpartition(".")
                raw = vars(vars(import_module(module))[cls])[name]
                obj = getattr(raw, "__func__", raw)
                receiver = not isinstance(raw, staticmethod)
            else:
                obj = vars(import_module(owner))[name]
                if aliases and inspect.isclass(obj):
                    classes.append((obj, aliases))
            signature, params = _signature(obj, receiver, row["parameters"])
        sections, problems = parse(doc or "")
        definition = nodes.get(source)
        line = getattr(definition, "lineno", 1)
        records[key] = {
            "file": row["source"],
            "line": line,
            "summary": row["summary"],
            "implemented_by": source,
            "documentation": row["documentation"],
            "role": row["role"],
            "visibility": row["visibility"],
            "aliases": aliases,
            "sections": sections,
            "signature": signature,
            "parameters": params,
            "attributes": row["attributes"].split(),
        }
        if (
            issues is not None
            and row["visibility"] in {"member", "export"}
            and row["role"] not in {"module", "value", "type-alias"}
        ):
            strict = row["role"] in GRAPH or row["role"] == "post"
            if strict and not vars(obj).get("__discover__", True):
                records[key]["discover"] = False
                strict = False
            problems.extend(validate(records[key], strict=strict, parameters=params if strict else None))
            issues.extend(diagnostics(key, row["source"], line, problems))
        if row["role"] in {"method", "property"}:
            if annotations := _member_annotations(nodes.get(source), params):
                records[key]["annotations"] = annotations
    for cls, aliases in classes:
        _member_aliases(cls, aliases, records)
    for record in records.values():
        record["aliases"].sort()
    return records
