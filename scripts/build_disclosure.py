"""Compile host snapshots and checked API records without any task or domain catalogue."""

from __future__ import annotations

import argparse
import gzip
import inspect
import json
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts.audit_api import GRAPH
from scripts.disclosure_api import _signature, api_records
from scripts.disclosure_docs import LEVELS, diagnostics, parse, validate
from scripts.disclosure_guides import guide_records
from scripts.disclosure_members import add_member_examples
from scripts.disclosure_operations import operation_doc

TARGET = ROOT / "pynbodyext/_disclosure.json.gz"
KINDS = dict(
    derived="derived",
    query_factories="query",
    statistics="statistic",
    transforms="bin_transform",
    axes="axis",
    syntax="syntax",
    posts="post",
    image_views="view",
)


def _api(nodes: dict, issues: list, rows=None) -> dict[str, str]:
    """Keep definition paths distinct from public imports, including same-named modules."""
    records = api_records(rows=rows, issues=issues)
    aliases = {key: "api/" + key for key in records}
    aliases.update({alias: "api/" + key for key, row in records.items() for alias in row["aliases"]})
    nodes["api"] = dict(kind="index", title="API by package", children=["api/pynbodyext"])
    for key, row in records.items():
        names = row.pop("aliases")
        sections = row["sections"]
        for field in ("parameters", "attributes"):
            values = row.pop(field)
            if values:
                sections[field.capitalize() + " list"] = "\n".join(values)
        if names:
            sections["Aliases"] = "\n".join(names)
        # A shared run() method has many unrelated subclasses. Never choose one arbitrarily.
        title = key
        if names and row["visibility"] != "member":
            title = min(names, key=lambda name: (name.count("."), len(name), name))
        nodes["api/" + key] = {"kind": "api", "title": title, **row}
    # A private implementation mixin can contribute public members without a class record.
    # Attach those members to the closest recorded ancestor and to their public receivers.
    for name, key in [(name, "api/" + name) for name in records] + list(aliases.items()):
        owner = name.rpartition(".")[0]
        while owner and owner not in records and owner not in aliases:
            owner = owner.rpartition(".")[0]
        if owner:
            parent = "api/" + owner if owner in records else aliases[owner]
            children = nodes[parent].setdefault("children", [])
            if key not in children and key != parent:
                children.append(key)
    for definition, record in records.items():
        if record["role"] == "module" or not nodes["api/" + definition].get("children"):
            continue
        path = "members/" + definition
        node = nodes["api/" + definition]
        nodes[path] = dict(
            kind="members", title="Methods and properties", owner=node["title"], children=node["children"]
        )
        node["children"] = [path]
    return aliases


def _guides(nodes: dict, guides: dict) -> None:
    nodes["guides"] = dict(kind="index", title="Guides", children=[])
    nodes["examples"] = dict(kind="index", title="Worked examples", children=[])
    for path, versions in guides.items():
        example = not path.endswith(".md")
        parent = "examples" if example else "guides"
        nodes[parent]["children"].append(path)
        nodes[path] = {"kind": "example" if example else "guide", **versions["en"]}


def _source(owner):
    """Report the defining line even for nested functions and decorated classes."""
    path = Path(inspect.getfile(inspect.unwrap(owner))).resolve().relative_to(ROOT)
    return path.as_posix(), inspect.getsourcelines(owner)[1]


def _registries(nodes, data, issues):
    """Use only host-published definitions. Never call factories to guess their outputs."""
    from pynbodyext.calculate import Post
    from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY
    from pynbodyext.calculate.bins.science import query_factories

    columns = DEFAULT_REGISTRY.derived_definitions()
    factories = query_factories()
    posts = Post.qualified()
    nodes["registry"] = dict(
        kind="index",
        title="Default registrations",
        children=[],
        sections={"Scope": "\n".join(data["scope"])},
        details=data["counts"],
    )
    for group, entries in data.items():
        if group == "counts" or not isinstance(entries, dict):
            continue
        parent = f"registry/{group}"
        nodes["registry"]["children"].append(parent)
        nodes[parent] = dict(kind="index", title=group, children=[])
        for name, metadata in entries.items():
            key = f"{parent}/{name}"
            nodes[parent]["children"].append(key)
            leaf = nodes[key] = dict(kind="registration", title=name, details=metadata)
            params = None
            if group == "derived":
                spec = columns[name]
                owner = spec.func
                doc = inspect.cleandoc(owner.__doc__ or "")
                if not metadata.get("factory") and spec.parameterized:
                    params = list(spec.signature.parameters)
            elif group in ("query_factories", "posts"):
                owner = (posts if group == "posts" else factories)[name]
                doc = inspect.cleandoc(owner.__doc__ or "")
                if inspect.isclass(owner) and doc.startswith(owner.__name__ + "("):
                    doc = ""  # dataclasses synthesize a signature when no docstring was authored
                leaf["signature"], params = _signature(owner, False, "")
                if group == "query_factories" and (column := getattr(owner, "__bin_factory__", None)):
                    if column not in columns or columns[column].func is not inspect.unwrap(owner):
                        raise ValueError(f"Invalid single-column factory {key} -> {column}")
                    leaf["alias_of"] = "binnd/derived/" + column
            else:
                doc, owner = operation_doc(group, name, metadata)
            file, line = _source(getattr(owner, "__bin_documented_by__", owner))
            if group == "derived":
                leaf["hidden"] = metadata["hidden"]
            sections, problems = parse(doc)
            leaf.update(
                summary=doc.partition("\n")[0].strip(),
                sections=sections,
                implemented_by=f"{owner.__module__}.{owner.__qualname__}",
                file=file,
                line=line,
            )
            problems.extend(validate(leaf, strict=group in ("derived", "posts", "query_factories"), parameters=params))
            issues.extend(diagnostics(key, file, line, problems))


def _index(nodes, aliases):
    """Build unique public IDs and ambiguous short-name choices from definitions."""
    tools = {}
    shortcuts = {}
    choices = {}
    for path, node in nodes.items():
        if node.get("visibility") == "export" and node["role"] in GRAPH and node.get("discover", True):
            kind = GRAPH[node["role"]]
            module = node["implemented_by"].rpartition(".")[0]
            system = vars(import_module(module)).get("__catalog_system__", "graph")
            name = node["title"].rsplit(".", 1)[-1]
            identity = f"{kind}/{name}"
        elif node["kind"] == "registration":
            _, group, name = path.split("/")
            kind = KINDS[group]
            if kind == "post":
                system = name.partition(".")[0]
                identity = "post/" + name
            else:
                system = "image" if kind == "view" else "binnd"
                part = "transform" if kind == "bin_transform" else kind
                identity = f"{system}/{part}/{name}"
            if "alias_of" in node:
                shortcuts[identity] = node["alias_of"]
                continue
            if kind == "post" and (api := aliases.get(node["implemented_by"])):
                node["api"] = api
                nodes[api].update(id=identity, tool_kind=kind, system=system)
        else:
            continue
        if identity in tools:
            raise ValueError(f"Duplicate tool ID {identity!r} in {path} and {tools[identity]}")
        tools[identity] = path
        node.update(id=identity, tool_kind=kind, system=system)
        if kind == "derived" and node["details"]["hidden"]:
            continue
        names = {name, name.rsplit(".", 1)[-1]}
        definition = nodes.get(node.get("api"), node)
        names.update(alias.rsplit(".", 1)[-1] for alias in definition["sections"].get("Aliases", "").splitlines())
        for short in sorted(names):
            choices.setdefault(short, []).append(identity)
    for alias, target in shortcuts.items():
        if target not in tools or alias in tools:
            raise ValueError(f"Invalid tool alias {alias} -> {target}")
        record = nodes[tools[target]]
        record.setdefault("shortcuts", []).append(alias)
        if not record.get("hidden"):
            candidates = choices.setdefault(alias.rsplit("/", 1)[-1], [])
            if target not in candidates:
                candidates.append(target)
    return dict(tools=dict(sorted(tools.items())), shortcuts=shortcuts, choices=choices)


def collect(*, live=False):
    """Check live sources for diagnostics or use the separately verified release inventories."""
    rows = None
    if live:
        from scripts.audit_api import audit
        from scripts.audit_registries import inventory

        rows = audit()
        # Normalize tuple and list metadata exactly as in the installed snapshot.
        data = json.loads(json.dumps(inventory(), allow_nan=False))
    else:
        data = json.loads((ROOT / "docs/agent/registries.json").read_text(encoding="utf-8"))
    issues = []
    nodes = {}
    aliases = _api(nodes, issues, rows)
    _registries(nodes, data, issues)
    _guides(nodes, guide_records())
    index = _index(nodes, aliases)
    return dict(
        schema_version=3, package_version=data["package_version"], nodes=nodes, aliases=aliases, levels=LEVELS, **index
    ), issues


def build():
    catalog, issues = collect()
    if issues:
        raise ValueError("\n".join(f"{e['file']}:{e['line']} {e['id']} {e['code']} {e['message']}" for e in issues))
    nodes = catalog["nodes"]
    add_member_examples(nodes)
    for key, node in nodes.items():
        for child in node.get("children", ()):
            if child not in nodes:
                raise ValueError(f"Broken disclosure link {key} -> {child}")
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--audit-docs", action="store_true", help="Audit live sources. Print JSON without writing files.")
    args = parser.parse_args()
    if args.audit_docs:
        catalog, issues = collect(live=True)
        print(json.dumps({"tools": len(catalog["tools"]), "issues": issues}, ensure_ascii=False, indent=2))
        raise SystemExit(int(bool(issues)))
    data = build()
    if args.check:
        if not TARGET.is_file() or json.loads(gzip.decompress(TARGET.read_bytes())) != data:
            raise SystemExit("Stale catalogue. Run python scripts/refresh_disclosure.py")
    else:
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        TARGET.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(f"{len(data['tools'])} tools, {len(data['nodes'])} nodes, {TARGET.stat().st_size} compressed bytes")


if __name__ == "__main__":
    main()
