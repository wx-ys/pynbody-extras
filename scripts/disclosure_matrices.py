"""Compile curated measurement choices into navigable, bilingual catalogue records.

The subjects and public names come from the measurement index. A matrix supplies
the scientific choices that cannot be derived from signatures or shared names.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

GUIDE = "docs/agent/matrices.md"
EXTRA_ACTIONS = ["compose", "derive", "calculator", "native"]
# These goals already have registered dependencies and verified examples in the pilot.
PILOT = {"bars": ("shape", "peak", "inertia"), "bar_pattern_speed": ("window",)}
LINKS = {
    "Parameters": "Parameters",
    "Definition": "Notes",
    "Output": "Returns",
    "Composition": "See Also",
    "Example": "Examples",
}


def _unique(pairs: list[tuple[str, object]]) -> dict:
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"Duplicate measurement key {key!r}")
        record[key] = value
    return record


def load_matrix(path: Path) -> dict:
    """Reject duplicate keys at any nesting depth, including localized checks."""
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Empty measurement matrix {path}")
    return data


def _identifier(name: str) -> None:
    if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]*", name):
        raise ValueError(f"Invalid matrix identifier {name!r}")


def _pair(value: list[str]) -> list[str]:
    if not isinstance(value, list) or len(value) != 2 or not all(isinstance(s, str) and s.strip() for s in value):
        raise ValueError(f"Expected English and Chinese text, got {value!r}")
    return value


def _validate(spec: dict) -> None:
    required = {"entry", "requires", "checks", "scope"}
    if set(spec) not in (required, required | {"via", "how"}):
        raise ValueError(f"Missing or unexpected route keys {set(spec) ^ required}")
    names = spec["requires"]
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and len(n.split()) == 1 and n.strip() == n for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"Expected distinct input identifiers, got {names!r}")
    _pair(spec["scope"])
    if not isinstance(spec["checks"], dict) or not spec["checks"]:
        raise ValueError("Each route needs explicit scientific prerequisites")
    for key, text in spec["checks"].items():
        _identifier(key)
        _pair(text)
    if "via" in spec:
        if not isinstance(spec["via"], list) or not spec["via"]:
            raise ValueError("A composition must name its upstream components")
        _pair(spec["how"])


def _operation(nodes: dict, aliases: dict, name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("Expected a public operation name")
    name = name if name.startswith("pynbodyext.") else "pynbodyext.properties." + name
    api = nodes.get(aliases.get(name), {})
    if api.get("visibility") not in {"export", "member"} or api["role"] in {
        "module",
        "type-alias",
        "value",
        "enum",
        "exception",
        "record",
        "result",
        "interface",
    }:
        raise ValueError(f"Expected a public operation, got {name}")
    return name


def _localized(spec: dict, common: dict, index: int) -> dict:
    details = {
        **common,
        "scope": spec["scope"][index],
        "checks": {name: text[index] for name, text in spec["checks"].items()},
    }
    if "how" in spec:
        details["how"] = spec["how"][index]
    return details


def make_route(
    nodes: dict, aliases: dict, allowed: list[str], goal: str, source: str, title: list[str], spec: dict
) -> dict:
    """Bind one input alternative to its scientific owner and verified upstream calls."""
    _identifier(source)
    _validate(spec)
    entry = _operation(nodes, aliases, spec["entry"])
    via = [_operation(nodes, aliases, name) for name in spec.get("via", [])]
    target = aliases[entry]
    children = [aliases[name] for name in [*via, entry]]
    if target not in allowed or target in children[:-1]:
        raise ValueError(f"Unexpected or circular target {entry} for {goal}/{source}")
    api = nodes[target]["sections"]
    links = {key: heading for key, heading in LINKS.items() if api.get(heading)}
    if "Yields" in api and "Output" not in links:
        links["Output"] = "Yields"
    if not {"Example", "Definition", "Output"} <= links.keys():
        raise ValueError(f"Missing worked example, definition or output on {entry}")
    action = "compose" if via else "measure"
    shared = {
        "goal": goal,
        "source": source,
        "entry": entry,
        "requires": spec["requires"],
        "action": action,
        "via": via,
    }
    route: dict = {
        "kind": "route",
        "title": source + " · " + title[0],
        "details": _localized(spec, shared, 0),
        "zh-CN": {"title": source + " · " + title[1], "details": _localized(spec, shared, 1)},
        "children": list(dict.fromkeys(children)),
        "section_links": links,
        "keywords": [goal, source, entry],
        "references": [action, GUIDE],
    }
    if via:
        links.pop("Composition", None)
        route["sections"] = {"Composition": spec["how"][0]}
        route["zh-CN"]["sections"] = {"Composition": spec["how"][1]}
    return route


def _add_goal(nodes: dict, aliases: dict, family: str, key: str, goal: str, spec: dict) -> None:
    _identifier(goal)
    if set(spec) != {"title", "sources"} or not isinstance(spec["sources"], dict) or not spec["sources"]:
        raise ValueError(f"Expected a goal and at least one source in {family}/{goal}")
    title = _pair(spec["title"])
    parent = key + "/" + goal
    children = []
    for source, route in spec["sources"].items():
        path = parent + "/" + source
        try:
            nodes[path] = make_route(nodes, aliases, nodes[family]["children"], goal, source, title, route)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        children.append(path)
    nodes[parent] = {
        "kind": "goal",
        "goal": goal,
        "title": title[0],
        "zh-CN": {"title": title[1]},
        "children": children,
        "references": [key],
        "keywords": [goal],
    }
    nodes[key]["children"].append(parent)


def add_matrices(nodes: dict, aliases: dict, subjects: tuple[str, ...], directory: Path) -> None:
    """Keep the original API children reachable and link each family to just one matrix."""
    for subject in subjects:
        table = load_matrix(directory / (subject + ".json"))
        for family in nodes["measure/" + subject]["children"]:
            module = family.rsplit("/", 1)[1]
            goals = table.pop(module, {})
            shared = PILOT.get(module, ()) if subject == "dynamics" else ()
            if not goals and not shared:
                raise ValueError(f"Missing goal matrix for {family}")
            key = family + "/matrix"
            nodes[family]["matrix"] = key
            nodes[key] = {
                "kind": "matrix",
                "title": "Choose a goal and available input",
                "section_owner": GUIDE,
                "section_links": {"Extension": "Extension"},
                "zh-CN": {"title": "选择分析目标和已有输入", "section_links": {"Extension": "扩展判断"}},
                "children": ["measure/bars/" + goal for goal in shared],
                "references": [GUIDE, *EXTRA_ACTIONS],
            }
            for goal, spec in goals.items():
                if goal in shared:
                    raise ValueError(f"Duplicate pilot goal in {family}/{goal}")
                _add_goal(nodes, aliases, family, key, goal, spec)
            nodes[family]["children"].insert(0, key)
        if table:
            raise ValueError(f"Unknown families under {subject}: {sorted(table)}")
