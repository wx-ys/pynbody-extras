"""Compile opt-in scientific routes and registry links from public NumPy docstrings."""

from __future__ import annotations

import json
import re

from scripts.disclosure_matrices import EXTRA_ACTIONS, GUIDE, _identifier, _unique, make_route

_REQUIRED = {"family", "goal", "source", "requires", "checks", "scope"}
_ALLOWED = _REQUIRED | {"title", "family_title", "via", "how"}


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty English description")
    return value.strip()


def collect_declarations(nodes: dict) -> tuple[list[tuple[str, dict]], dict[str, str]]:
    """Keep routing metadata out of user-facing prose. Never promote an unlisted name."""
    routes = []
    registrations = {}
    for key, api in nodes.items():
        if api.get("kind") != "api" or "Discovery" not in api["sections"]:
            continue
        try:
            if api["visibility"] != "export" or api["role"] in {"module", "value", "type-alias"}:
                raise ValueError("Declare a public class or function, respecting module __all__")
            sections = api["sections"]
            if (
                not api["summary"].endswith(".")
                or not sections.get("Notes")
                or ">>>" not in sections.get("Examples", "")
            ):
                raise ValueError("Provide a one-sentence summary, Notes and worked Examples")
            decoded = json.loads(sections.pop("Discovery"), object_pairs_hook=_unique)
            declarations = decoded if isinstance(decoded, list) else [decoded]
            if not declarations:
                raise ValueError("Empty Discovery section")
            for rule in declarations:
                if not isinstance(rule, dict):
                    raise ValueError("Expected a JSON object or list of objects")
                if set(rule) == {"registration"}:
                    path = _text(rule["registration"])
                    if not re.fullmatch(r"registry/\w+/[^/\s]+", path) or path in registrations:
                        raise ValueError(f"Invalid or duplicate registration {path}")
                    registrations[path] = key
                elif _REQUIRED <= rule.keys() <= _ALLOWED:
                    routes.append((key, rule))
                else:
                    raise ValueError(f"Missing {_REQUIRED - rule.keys()} or unexpected {rule.keys() - _ALLOWED}")
        except ValueError as exc:
            raise ValueError(f"{key} Discovery: {exc}") from exc
    return routes, registrations


def _create_family(nodes: dict, path: str, api: dict, rule: dict) -> None:
    subject = path.rsplit("/", 1)[0]
    if subject not in nodes or "family_title" not in rule:
        raise ValueError(f"Unknown family {path}. Use a known subject and supply family_title for a new family")
    sections = api["sections"]
    required = {"Notes", "Examples", "See Also"}
    if not required <= sections.keys() or not ({"Returns", "Yields"} & sections.keys()):
        raise ValueError("A new family needs Notes, Examples, See Also and Returns or Yields")
    matrix = path + "/matrix"
    links = {
        "Definition": "Notes",
        "Output": "Returns" if "Returns" in sections else "Yields",
        "Composition": "See Also",
        "Example": "Examples",
    }
    if "Parameters" in sections:
        links["Inputs"] = "Parameters"
    nodes[path] = {
        "kind": "task",
        "title": _text(rule["family_title"]),
        "matrix": matrix,
        "children": [matrix],
        "section_links": links,
        "details": {
            "entry": api["title"],
            "input_kind": rule["source"],
            "requires": rule["requires"],
            "check": rule["scope"],
        },
    }
    if "Inputs" not in links:
        nodes[path]["sections"] = {"Inputs": ", ".join(rule["requires"])}
    nodes[matrix] = {
        "kind": "matrix",
        "title": "Choose a goal and available input",
        "section_owner": GUIDE,
        "section_links": {"Extension": "Extension"},
        "children": [],
        "references": [GUIDE, *EXTRA_ACTIONS],
    }
    nodes[subject]["children"].append(path)


def _spec(api: dict, rule: dict) -> dict:
    """Adapt English text to the same validation as the original paired route authoring format."""

    def pair(value: object) -> list[str]:
        return [_text(value)] * 2

    if not isinstance(rule["checks"], dict):
        raise ValueError("checks must map names to prerequisites")
    spec = {
        "entry": api["title"],
        "requires": rule["requires"],
        "checks": {k: pair(v) for k, v in rule["checks"].items()},
        "scope": pair(rule["scope"]),
    }
    if "via" in rule or "how" in rule:
        spec.update(via=rule.get("via"), how=pair(rule.get("how")))
    return spec


def _connect(nodes: dict, aliases: dict, target: str, rule: dict) -> None:
    family = _text(rule["family"])
    if not re.fullmatch("measure/[a-z][a-z0-9_]*/[a-z][a-z0-9_]*", family):
        raise ValueError(f"Invalid family path {family!r}")
    api = nodes[target]
    goal, source = rule["goal"], rule["source"]
    _identifier(goal)
    _identifier(source)
    title = _text(rule.get("title", api["summary"]))
    cell = make_route(nodes, aliases, [target], goal, source, [title] * 2, _spec(api, rule))
    cell.pop("zh-CN")
    if "Composition" not in cell["section_links"] and "via" not in rule:
        raise ValueError("Include See Also or document an explicit composition with via and how")
    if family not in nodes:
        _create_family(nodes, family, api, rule)
    topic = nodes[family]
    if topic.get("kind") != "task" or not topic.get("matrix"):
        raise ValueError(f"Expected a measurement family, got {family}")
    if "family_title" in rule and _text(rule["family_title"]) != topic["title"]:
        raise ValueError(f"Conflicting title for {family}")
    matrix = topic["matrix"]
    parent = matrix + "/" + goal
    goals = nodes[matrix]["children"]
    if any(nodes[k]["goal"] == goal and k != parent for k in goals):
        raise ValueError(f"Cannot replace the shared pilot goal {goal}")
    if parent not in nodes:
        nodes[parent] = {"kind": "goal", "title": title, "goal": goal, "children": [], "references": [matrix]}
        goals.append(parent)
    key = parent + "/" + source
    if key in nodes:
        raise ValueError(f"Duplicate scientific route {key}")
    if "title" in rule and nodes[parent]["title"] != title:
        raise ValueError(f"Conflicting title for {parent}")
    if target not in topic["children"]:
        topic["children"].append(target)
    nodes[parent]["children"].append(key)
    nodes[key] = cell


def connect_routes(nodes: dict, aliases: dict, routes: list[tuple[str, dict]]) -> None:
    """Resolve new families before adding sibling tools irrespective of module order."""
    for target, rule in sorted(routes, key=lambda pair: "family_title" not in pair[1]):
        try:
            _connect(nodes, aliases, target, rule)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{target} Discovery: {exc}") from exc
