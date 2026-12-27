"""Locate a symbol, module or registered capability and its local checks without loading providers."""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import re
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts.disclosure_guides import markdown_lines
from tests.import_graph import PACKAGE, module_name, package_name, resolved_module, runtime_import_nodes


@cache
def catalogue():
    """The release catalogue already joins the API inventory, aliases and registrations."""
    with gzip.open(ROOT / PACKAGE / "_disclosure.json.gz", "rt", encoding="utf-8") as data:
        return json.load(data)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def guides():
    docs = ROOT / "docs"
    yield from (ROOT / PACKAGE).rglob("REFERENCE.md")
    for directory in (docs, docs / "adr", docs / "design", docs / "agent"):
        yield from (p for p in directory.glob("*.md") if not p.name.endswith(".zh-CN.md") and p.name != "locate.md")


def sections():
    """Ignore fenced example comments and return one-based, non-overlapping sections."""
    for path in guides():
        lines = path.read_text(encoding="utf-8").splitlines()
        start = None
        for i, (line, outside) in enumerate(markdown_lines(lines)):
            if outside and line.startswith("#"):
                if start is not None:
                    yield path, start + 1, i, lines[start:i]
                start = i
        if start is not None:
            yield path, start + 1, len(lines), lines[start:]


def find(query):
    """Search descriptions, tool identities and contract headings before reading a definition."""
    terms = query.casefold().split()

    def matches(text):
        return all(word in text.casefold() for word in terms)

    api = set()
    for node in catalogue()["nodes"].values():
        if "file" not in node:
            continue
        label = node.get("id", node["title"])
        title = f"{label} {node['title']} {node.get('role', '')}"
        summary = node.get("summary", "")
        if matches(title + " " + summary):
            api.add((not matches(title), f"{label}  {summary}"))
    contracts = set()
    for path, line, _, lines in sections():
        if matches(lines[0] + (" " + path.stem if line == 1 else "")):
            contracts.add(f"{relative(path)}:{line}  {lines[0]}")
    return {"api": [item for _, item in sorted(api)], "contracts": sorted(contracts)}


def resolve(query, sources):
    cat = catalogue()
    nodes = cat["nodes"]
    if query.endswith(".py"):
        query = module_name(ROOT / query.replace("\\", "/"), ROOT)
        key = "api/" + query
    else:
        key = cat["tools"].get(query, cat["aliases"].get(query, query))
    if key not in nodes and not query.startswith(PACKAGE + "."):
        choices = {key for name, key in cat["aliases"].items() if name.endswith("." + query)}
        if not choices:
            # A new class or member may be under development, absent from the last snapshot.
            declaration = re.compile(rf"^(?:class|def|async def) {re.escape(query.split('.')[0])}\b", re.M)
            choices = {f"{mod}.{query}" for mod, p in sources.items() if declaration.search(p.read_text("utf-8"))}
        if len(choices) > 1:
            names = sorted(nodes.get(k, {}).get("id", k.removeprefix("api/")) for k in choices)
            raise ValueError("Choose one of " + ", ".join(names))
        if choices:
            key = choices.pop()
    item = nodes.get(key, {})
    owner = nodes.get(item.get("api"), item)
    definition = item.get("implemented_by", key.removeprefix("api/"))
    module = definition
    while module and module not in sources:
        module = module.rpartition(".")[0]
    if not module:
        raise ValueError(f"No source for {query!r}. Try --find or a qualified definition.")
    if owner.get("role") in ("value", "type-alias"):
        module, definition = binding(sources, module, definition)
    return sources[module], definition, owner, item.get("id")


def binding(sources, module, definition):
    """Value exports are per-path in the inventory. Follow explicit bindings, including lazy typing aliases."""
    seen = set()
    while definition not in seen:
        seen.add(definition)
        path = sources[module]
        name = definition.rsplit(".", 1)[-1]
        tree = ast.parse(path.read_bytes())
        package = package_name(path, ROOT)
        candidates = {
            (resolved_module(node, package), alias.name)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
            if (alias.asname or alias.name) == name
        }
        # A lazy facade may use a literal name group and return getattr(child, name).
        for hook in tree.body:
            if isinstance(hook, ast.FunctionDef) and hook.name == "__getattr__":
                for branch in hook.body:
                    if isinstance(branch, ast.If) and any(
                        isinstance(n, ast.Constant) and n.value == name for n in ast.walk(branch.test)
                    ):
                        candidates.update((child, name) for _, child, _ in imports(branch, package) if child in sources)
        if len(candidates) != 1:
            break
        target, attr = candidates.pop()
        if target not in sources:
            break
        module, definition = target, f"{target}.{attr}"
    return module, definition


def definition_node(tree, module, definition):
    """Locate the current class, method or nested registration even after lines have moved."""
    node = tree
    for name in definition.removeprefix(module).strip(".").replace(".<locals>.", ".").split("."):
        if not name:
            break
        for candidate in getattr(node, "body", ()):
            if getattr(candidate, "name", None) == name:
                node = candidate
                break
            if isinstance(candidate, (ast.Assign, ast.AnnAssign)):
                targets = candidate.targets if isinstance(candidate, ast.Assign) else [candidate.target]
                if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                    node = candidate
                    break
        else:
            raise ValueError(f"Cannot locate {definition} in live source. Check the definition or refresh disclosure.")
    return node


def imports(tree, package):
    for node in runtime_import_nodes(tree):
        base = resolved_module(node, package) + "." if isinstance(node, ast.ImportFrom) else ""
        for alias in node.names:
            path = base + alias.name
            if path == PACKAGE or path.startswith(PACKAGE + "."):
                yield alias.asname or alias.name.split(".")[0], path, alias.lineno


def import_sites(tree, package, aliases, module=None):
    """Include renamed imports and qualified uses through imported modules."""
    qualified = set()
    for local, path, line in imports(tree, package):
        if path in aliases or path.rpartition(".")[0] == module:
            yield line
        for name in aliases:
            if name.startswith(path + "."):
                qualified.add((path if local == PACKAGE else local) + name[len(path) :])
    if qualified:
        for attr in ast.walk(tree):
            if isinstance(attr, ast.Attribute) and any(name.endswith("." + attr.attr) for name in qualified):
                if ast.unparse(attr) in qualified:
                    yield attr.lineno


def impact(sources, source, aliases, module, member, tool):
    """Prefilter source text before parsing possible consumers. Test hits are textual leads."""
    if module:
        aliases = aliases | {
            alias
            for alias, key in catalogue()["aliases"].items()
            if catalogue()["nodes"][key].get("file") == relative(source)
            and catalogue()["nodes"][key].get("visibility") == "export"
        }
    names = {name.split(".")[-1] for name in aliases}
    if tool:
        names.add(tool.rsplit("/", 1)[-1])
    pattern = re.compile(r"\b(?:" + "|".join((r"(?<!\.)" if "." in n else "") + re.escape(n) for n in names) + r")\b")
    callers = []
    consumers = {}
    for path in sources.values():
        if path == source and not member:
            continue
        text = path.read_text(encoding="utf-8")
        if pattern.search(text):
            tree = ast.parse(text)
            lines = set(import_sites(tree, package_name(path, ROOT), aliases, module))
            if member:
                lines.update(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == member)
            if lines and path != source:
                consumers.setdefault(path.stem, set()).update(
                    n.name
                    for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")
                )
            callers.extend(f"{relative(path)}:{line}" for line in sorted(lines))
    tests = []
    related = []
    for path in (ROOT / "tests").rglob("test_*.py"):
        if path.name == "test_locate.py":
            continue
        text = path.read_text(encoding="utf-8")
        count = len(pattern.findall(text))
        if count:
            tests.append((-count, relative(path)))
        elif consumers:
            # Require both a matching test module and a name defined by that caller.
            for stem, public in consumers.items():
                if path.stem.endswith("_" + stem) and public.intersection(re.findall(r"\b\w+\b", text)):
                    related.append(relative(path))
                    break
    return callers, [path for _, path in sorted(tests)], sorted(related)


def nearest(source):
    return next(p / "AGENTS.md" for p in source.parents if (p / "AGENTS.md").exists())


def reading(source, role, name, callers):
    """Use the closest maintenance guide and matching sections in enduring documentation."""
    guide = nearest(source)
    tests = {}
    consumers = set()
    links = re.compile(r"\]\(([^)]+/test_\w+\.py)\)")
    for site in sorted({ROOT / c.partition(":")[0] for c in callers} | {source}):
        scope = nearest(site)
        for line in scope.read_text(encoding="utf-8").splitlines():
            exact = site == source and (f"`{name}`" in line or f"`{role}`" in line)
            if exact:
                for link in re.findall(r"\]\(([^)]+\.py)\)", line):
                    path = (scope.parent / link).resolve()
                    if path.is_relative_to(ROOT / PACKAGE) and path.is_file() and path != source:
                        consumers.add(relative(path))
            for link in links.findall(line):
                direct = f"]({site.name})" in line or site.stem.lstrip("_") in link
                if direct or site == source:
                    path = (scope.parent / link).resolve()
                    if path.is_file():
                        rank = -2 if exact else -1 if site == source and direct else 0 if direct else 1
                        tests[relative(path)] = min(tests.get(relative(path), 2), rank)
    docs = []
    match = re.compile(rf"\b{re.escape(name)}\b")
    for path, start, end, lines in sections():
        hook = path.name == "implementation.md" and lines[0] == f"## {role}"
        if hook or any(
            match.search(line) and not re.search(rf"(Appendix|Table) {re.escape(name)}\b", line) for line in lines
        ):
            docs.append((not hook, path.name != "REFERENCE.md", f"{relative(path)}:{start}-{end}"))
    ranked = sorted(tests, key=tests.get)
    direct_tests = [t for t in ranked if tests[t] < 0]
    return [relative(guide), *(loc for _, _, loc in sorted(docs))], direct_tests, ranked, sorted(consumers)


def locate(query):
    """Return a full evidence set for a single definition, preserving ambiguous names."""
    sources = {module_name(path, ROOT): path for path in sorted((ROOT / PACKAGE).rglob("*.py"))}
    source, definition, owner, tool = resolve(query, sources)
    text = source.read_text(encoding="utf-8")
    tree = ast.parse(text)
    module = module_name(source, ROOT)
    node = definition_node(tree, module, definition)
    if node is tree:
        first, last = 1, len(text.splitlines())
    else:
        first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))])
        last = node.end_lineno
    member = (
        definition.rsplit(".", 1)[-1]
        if any(isinstance(cls, ast.ClassDef) and node in cls.body for cls in tree.body)
        else None
    )
    role = (
        owner.get("role")
        or owner.get("tool_kind")
        or ("method" if member else "module" if node is tree else "internal")
    )
    exports = sorted(owner.get("sections", {}).get("Aliases", "").splitlines(), key=len)
    used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    dependencies = {
        name for local, name, _ in imports(tree, package_name(source, ROOT)) if local in used or node is tree
    }
    if node is not tree:
        dependencies.update(
            f"{module}.{item.name}"
            for item in tree.body
            if isinstance(item, (ast.FunctionDef, ast.ClassDef)) and item.name in used and item != node
        )
    callers, tests, related = impact(
        sources, source, {definition, *exports}, module if node is tree else None, member, tool
    )
    name = owner["title"] if owner.get("kind") == "registration" else definition.rsplit(".", 1)[-1]
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        local = {
            n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.Name) and n.id == node.name and not first <= n.lineno <= last
        }
        callers.extend(f"{relative(source)}:{line}" for line in sorted(local))
    docs, focused, integration, consumers = reading(source, role, name, callers)
    return {
        "definition": f"{relative(source)}:{first}-{last}",
        "symbol": definition,
        "role": role,
        "tool": tool,
        "summary": owner.get("summary", ""),
        "exports": exports,
        "guides": docs,
        "dependencies": sorted(dependencies, key=lambda name: (not name.startswith("pynbodyext.kernels."), name)),
        "callers": callers,
        "consumers": consumers,
        "tests": tests,
        "integration": list(dict.fromkeys([*focused, *related, *integration])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="tool ID, symbol, module or package file")
    parser.add_argument("--find", action="store_true", help="search API summaries and contract headings")
    parser.add_argument("--limit", type=int, default=4, help="items per group in text output")
    parser.add_argument("--json", action="store_true", help="return all matches as JSON")
    args = parser.parse_args()
    if args.limit < 1 or not args.query.strip():
        parser.error("Supply a query and a positive limit.")
    try:
        result = find(args.query) if args.find else locate(args.query)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result))
        return
    for key, values in result.items():
        if not values:
            continue
        if isinstance(values, str):
            print(key, values)
            continue
        more = len(values) - args.limit
        print(key, f"(+{more} with --json)" if more > 0 else "")
        if key in ("tests", "integration"):
            print("  python -m pytest -q", *values[: args.limit])
        else:
            for value in values[: args.limit]:
                print(" ", value)


if __name__ == "__main__":
    main()
