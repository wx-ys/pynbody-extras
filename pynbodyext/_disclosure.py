"""Read the packaged analysis catalogue on demand using only the standard library."""

from __future__ import annotations

from functools import cache
from typing import Any


@cache
def _catalog() -> dict[str, Any]:
    import gzip
    import json
    from importlib.resources import files

    data = files("pynbodyext").joinpath("_disclosure.json.gz").read_bytes()
    catalog: dict[str, Any] = json.loads(gzip.decompress(data))
    if catalog["schema_version"] != 2:
        raise ValueError("Unsupported disclosure schema")
    return catalog


def _descendants(nodes: dict[str, Any], path: str, *, follow_matrices: bool = True) -> set[str]:
    """Follow actual links, including pilot routes shared by multiple branches."""
    pending = [path]
    found = set()
    while pending:
        key = pending.pop()
        if key not in found:
            found.add(key)
            for child in nodes[key].get("children", ()):
                if follow_matrices or nodes[child]["kind"] != "matrix":
                    pending.append(child)
    return found


# Translate a small vocabulary at query time. The installed API records,
# operation identifiers and scientific prerequisites stay in English.
_SEARCH_TERMS = {
    "半质量半径": "half mass radius",
    "半光半径": "half light radius",
    "旋转支撑": "rotation support",
    "转动支撑": "rotation support",
    "旋转曲线": "rotation curve",
    "质量流率": "shell mass flux",
    "质量通量": "mass flux",
    "恒星形成率": "star formation rate",
    "恒星棒": "stellar bar",
    "恒星": "stellar",
    "气体": "gas",
    "视向速度": "line of sight velocity",
    "视线": "sightline",
    "相机": "camera",
    "投影": "projected",
    "三维": "spherical",
}


def _terms(text: str) -> set[str]:
    """Split English phrases and Python identifiers into search terms."""
    import re

    separated = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    words = set(re.findall(r"[a-z][a-z0-9]*", separated.casefold()))
    words.update(re.findall(r"[a-z][a-z0-9]*", text.casefold()))
    return words - {"a", "an", "and", "at", "by", "for", "from", "in", "of", "on", "the", "to", "with"}


@cache
def _route_index() -> dict[str, dict[str, int]]:
    """Index installed labels once, giving less weight to incidental words in checks."""
    catalog = _catalog()
    index: dict[str, dict[str, int]] = {}
    for key, node in catalog["nodes"].items():
        if node["kind"] != "route":
            continue
        route = node["details"]
        api = catalog["nodes"][catalog["aliases"][route["entry"]]]
        context = [
            *route["via"],
            *node.get("keywords", []),
            route["scope"],
            route.get("how", ""),
            *route["checks"].values(),
        ]
        labels = [node["title"], route["goal"], route["entry"].rsplit(".", 1)[1]]
        inputs = [route["source"], *route["requires"], api["summary"]]
        for weight, parts in ((1, context), (2, inputs), (3, labels)):
            for term in _terms(" ".join(parts)):
                index.setdefault(term, {})[key] = weight
    return index


def _route_search(nodes: dict[str, Any], path: str, phrase: str) -> list[str]:
    """Rank textual matches, without treating a matching term as evidence."""
    from math import log1p

    index = _route_index()
    scope = _descendants(nodes, path) if path else None
    scores: dict[str, float] = {}
    if not phrase.isascii():
        for term, translation in _SEARCH_TERMS.items():
            phrase = phrase.replace(term, f" {translation} ")
    for word in sorted(_terms(phrase)):
        matches = index.get(word)
        if not matches:
            continue
        rarity = 1 / log1p(len(matches))
        for key, weight in matches.items():
            if scope is None or key in scope:
                scores[key] = scores.get(key, 0) + weight * rarity
    return sorted(scores, key=lambda k: (-scores[k], k))


def _search(nodes: dict[str, Any], path: str, query: str) -> list[str]:
    """Rank exact names and curated terms ahead of partial names and summaries."""
    candidates = _descendants(nodes, path) if path else set(nodes)
    # Inherited methods have one definition across many receivers. A scoped search
    # may match only the receiver classes or member lists reached in that branch.
    owners = {key.replace("members/", "api/", 1) for key in candidates} if path else set()
    lookup = _catalog()["aliases"]
    hits = []
    for key in candidates:
        node = nodes[key]
        terms = (node["title"], key, node["title"].rsplit(".", 1)[-1], *node.get("keywords", ()))
        names = [name.casefold() for name in terms]
        sections = node.get("sections", {})
        if node["kind"] == "topic":
            names.append(key.rsplit("/", 1)[-1])
        if node["kind"] == "guide":
            names.append(key.rsplit("/", 1)[-1].removesuffix(".md").replace("_", " ").casefold())
            names.extend(s.casefold() for s in sections)
        aliases = sections.get("Aliases", "")
        if path and node.get("visibility") == "member":
            aliases = "\n".join(
                alias for alias in aliases.splitlines() if lookup.get(alias.rpartition(".")[0]) in owners
            )
        aliases = aliases.casefold()
        if query in names or query in aliases.splitlines():
            rank = 0
        elif any(query in name for name in names) or (
            ("." in query or node.get("visibility") != "member") and query in aliases
        ):
            rank = 1
        elif query in node.get("summary", "").casefold():
            rank = 2
        else:
            continue
        topic = node["kind"] in {"action", "topic"}
        internal = node["kind"] == "api" and node["visibility"] != "export"
        hits.append((rank, not topic, internal, key))
    return [hit[-1] for hit in sorted(hits)]


def _sections(node: dict[str, Any]) -> dict[str, str]:
    """Show the initial inputs separately from the final operation's arguments."""
    sections: dict[str, str] = node.get("sections", {})
    if node["kind"] != "route":
        return sections
    route = node["details"]
    names = ", ".join(route["requires"])
    checks = [f"- {key}: {text}" for key, text in route["checks"].items()]
    return {"Inputs": "\n".join([names, *checks]), **sections}


def _member_material(node: dict[str, Any], result: dict[str, Any], level: int) -> dict[str, Any]:
    """Prefer authored member sections. Resolve shared hooks on the actual receiver only."""
    import re

    sections = node["sections"]
    own = ("Description", "Notes") if level == 3 else ("Examples",)
    if any(sections.get(s) for s in own):
        result["origin"] = "member"
        return node

    catalog = _catalog()
    title = result.get("title", node["title"])
    owner, _, member = title.rpartition(".")
    target = catalog["nodes"].get(catalog["aliases"].get(owner), {})
    parent = target.get("sections", {})
    if owner == "pynbodyext.calculate.bins.science.ScienceQueries":
        source = "registry/query_factories/" + member
        registration = catalog["nodes"].get(source)
        if registration and registration.get("sections"):
            result.update(origin="registration", source=source)
            return {**node, "sections": {**sections, **registration["sections"]}}

    # Only a binding to an actual class can supply an owner example. A shared
    # mixin has no default concrete receiver, even if it has many aliases.
    hook = member in {"__call__", "run", "execute", "calculate", "process", "calculate_with_params"}
    result["origin"] = "contract"
    if level == 4:
        declaring_class = node["title"].rsplit(".", 2)[-2]
        receiver = owner.rsplit(".", 1)[-1]
        example = node["access"].replace(f"the {declaring_class} ", f"the {receiver} ", 1)
        workflow = parent.get("Examples", "")
        # Share an actual worked application if a prompt uses this member.
        # Keep the explicit binding when a workflow also uses other objects.
        if hook and workflow:
            result.update(origin="owner", source=owner)
            example = f"Public workflow for {owner}.{member}\n\n" + workflow
        elif re.search(rf"^(?:>>>|\.\.\.) .*\.{re.escape(member)}\b", workflow, re.MULTILINE):
            result.update(origin="owner", source=owner)
            example += f"\n\nRelated {owner} example\n\n" + workflow
        return {**node, "sections": {**sections, "Examples": example}}

    definition = [node["summary"]]
    if sections.get("Returns") or sections.get("Yields"):
        definition.append(sections.get("Returns") or sections["Yields"])
    elif annotation := node.get("annotations", {}).get("return"):
        definition.append("Declared result: " + annotation)
    if member == "declared_dependencies" and "declarative fields" in node["summary"]:
        definition.append(
            "These are other calculator objects needed by the plan. "
            "To check required particle fields, consult the measurement inputs."
        )
    elif (hook or member == "vectorized_call" or owner.endswith(".BinAxis")) and (
        context := parent.get("Notes") or parent.get("Description")
    ):
        result.update(origin="owner", source=owner)
        definition.append(f"{owner} context\n" + context)
    elif target.get("summary"):
        result.update(origin="owner", source=owner)
        definition.append(f"{owner}\n" + target["summary"])
    else:
        # The audit includes some private implementation mixins and helper
        # classes without a public alias. Describe what is actually known.
        access = "Attribute" if node["role"] == "property" else "Bound operation"
        definition.append(f"{access} on {owner}: {member}" + node["signature"])
    return {**node, "sections": {**sections, "Notes": "\n\n".join(definition)}}


def _section(result: dict[str, Any], node: dict[str, Any], section: str, start: int, max_chars: int) -> dict[str, Any]:
    """Read one heading locally or follow a link to its API or guide."""
    key = result["path"]
    if node.get("visibility") == "member":
        if section.casefold() in {"examples", "example"}:
            node = _member_material(node, result, 4)
        elif section.casefold() in {"notes", "definition"}:
            node = _member_material(node, result, 3)
    sections = _sections(node)
    links = node.get("section_links", {})
    aliases = {}
    if node["kind"] in {"api", "registration"}:
        aliases = {
            "Example": "Examples",
            "Definition": "Notes" if "Notes" in sections else "Description",
            "Output": "Returns" if "Returns" in sections else "Yields",
            "Inputs": "Parameters",
            "Composition": "See Also",
        }
    labels = set(sections) | set(links) | set(aliases)
    if section not in labels:
        matches = [name for name in labels if name.casefold() == section.casefold()]
        if len(matches) == 1:
            section = matches[0]
    heading = section if section in sections else aliases.get(section, section)
    if section in links:
        entry = node.get("section_owner") or node["details"]["entry"]
        catalog = _catalog()
        target = catalog["nodes"][catalog["aliases"].get(entry, entry)]
        body = target["sections"][links[section]]
        result.update(entry=entry, source_section=links[section])
    elif heading in sections:
        body = sections[heading]
        if heading != section:
            result["source_section"] = heading
    else:
        raise KeyError(f"Unknown section {section!r} for {key!r}. Choose from {[*sections, *links]}")
    end = start + max_chars
    result.update(section=section, content=body[start:end])
    if end < len(body):
        result["next_start"] = end
    return result


def _assessment(
    route: dict[str, Any], fields: list[str] | tuple[str, ...] | None, checks: dict[str, bool] | None
) -> dict[str, Any]:
    """Compare explicit declarations only. Never infer a scientific prerequisite from a field name."""
    if fields is not None and (
        not isinstance(fields, (list, tuple)) or any(not isinstance(f, str) or not f.strip() for f in fields)
    ):
        raise ValueError("fields must be a list or tuple of nonempty input names")
    if checks is not None and (
        not isinstance(checks, dict) or any(k not in route["checks"] or type(v) is not bool for k, v in checks.items())
    ):
        raise ValueError(f"Supply booleans for the listed checks: {list(route['checks'])}")
    checks = checks or {}
    available = set(fields or ())
    missing = [] if fields is None else [f for f in route["requires"] if f not in available]
    unknown = ["fields"] if fields is None else []
    unknown.extend(k for k in route["checks"] if k not in checks)
    failed = [k for k in route["checks"] if checks.get(k) is False]
    status = "blocked" if missing or failed else "verify" if unknown else "ready"
    return {"status": status, "missing": missing, "unknown": unknown, "failed": failed}


def _choice(
    nodes: dict[str, Any], key: str, goal: str | None, source: str | None
) -> tuple[str, list[str] | None, dict[str, Any] | None]:
    """Resolve only declared edges. A source without a goal leaves a list of choices."""
    if any(s is not None and (not isinstance(s, str) or not s.strip()) for s in (goal, source)):
        raise ValueError("Use a nonempty goal or source identifier")
    node = nodes[key]
    if goal is None and source is None:
        choice = node["kind"] == "matrix" or "goal" in node or node.get("matrix") == key
        return key, None, {"status": "choose"} if choice else None
    if not key and goal is not None and source is not None:
        matches = [
            path
            for path, record in nodes.items()
            if record["kind"] == "route" and record["details"]["goal"] == goal and record["details"]["source"] == source
        ]
        if len(matches) == 1:
            return matches[0], None, None
        if matches:
            return "measure", matches, {"status": "choose", "goal": goal, "source": source}
    return _family_choice(nodes, node.get("matrix", key), goal, source)


def _family_choice(
    nodes: dict[str, Any], key: str, goal: str | None, source: str | None
) -> tuple[str, list[str] | None, dict[str, Any] | None]:
    """Match identifiers only within a selected family, matrix or goal."""
    node = nodes[key]
    if node["kind"] != "matrix" and node.get("matrix") != key:
        if goal is not None or "goal" not in node:
            raise ValueError("Use query with routes=True for text, or select a family and its exact goal/source IDs")
        goals = [key]
    else:
        goals = node["children"]
        if goal is not None:
            goals = [p for p in goals if nodes[p]["goal"] == goal]
            if not goals:
                return key, None, {"status": "unlisted", "goal": goal}
            key = goals[0]
    if source is None:
        return key, None, {"status": "choose"}
    routes = [r for g in goals for r in nodes[g]["children"] if nodes[r]["details"]["source"] == source]
    if not routes:
        return key, None, {"status": "blocked", "source": source, "missing": ["source"]}
    if "goal" in nodes[key]:
        return routes[0], None, None
    return key, routes, {"status": "choose", "source": source}


_LEVELS = ("names", "summary", "contract", "science", "examples", "implementation")
_NON_TOOLS = {"module", "value", "type-alias"}


def _depth(level: str | int | None, evidence: bool) -> int:
    if level is None:
        return 2 if evidence else 1
    for i, label in enumerate(_LEVELS):
        if (type(level) is int and level == i) or (isinstance(level, str) and level.lower() in (label, f"l{i}")):
            return i
    raise ValueError(f"Use L0 to L5 or a level name from {_LEVELS}")


def _matches_role(node: dict[str, Any], role: str | None) -> bool:
    kind = node["role"]
    if node["visibility"] == "member":
        return role in ("member", "all", kind)
    if role == "class":
        return kind != "function"
    return role is None or role in ("all", kind)


@cache
def _tools() -> dict[str, tuple[str, ...]]:
    """Index each definition once, with importable names first where available."""
    return {
        key: tuple(node["sections"].get("Aliases", "").splitlines())
        for key, node in _catalog()["nodes"].items()
        if node.get("visibility") in ("export", "member") and node["role"] not in _NON_TOOLS
    }


def _listing(path: str, key: str, role: str | None, query: str | None) -> list[tuple[str, str]]:
    """Keep receiver spelling within a scope and collapse re-exports before paging."""
    catalog = _catalog()
    nodes = catalog["nodes"]
    tools = _tools()
    roles = {nodes[k]["role"] for k in tools} | {"member", "all"}
    if role is not None and (not isinstance(role, str) or role not in roles):
        raise ValueError(f"Unknown role. Choose from {sorted(roles)}")
    scope = None if key in ("", "api", "api/pynbodyext") else _descendants(nodes, key, follow_matrices=False)
    owner = nodes[key].get("owner") if key else None
    if key in tools and nodes[key]["visibility"] == "export":
        owner = nodes[key]["title"] if path.startswith("api/") else path
    module = key.removeprefix("api/") if scope is not None and nodes[key].get("role") == "module" else ""
    rows = []
    for candidate, names in tools.items():
        node = nodes[candidate]
        if not _matches_role(node, role):
            continue
        name = node["title"]
        if module:
            parts = 2 if node["visibility"] == "member" else 1
            local = [n for n in names if n.rsplit(".", parts)[0] == module]
            if not local and candidate.removeprefix("api/").rsplit(".", parts)[0] != module:
                continue
            if local:
                name = min(local, key=lambda n: (n.count("."), len(n), n))
        elif scope is not None:
            if candidate not in scope:
                continue
            if node["visibility"] == "member":
                local = [n for n in names if catalog["aliases"].get(n.rpartition(".")[0]) in scope]
                if owner:
                    local = [n for n in names if n.rpartition(".")[0] == owner]
                if local:
                    name = local[0]
        if query and query.casefold() not in (name + " " + node["summary"]).casefold():
            continue
        rows.append((name, candidate))
    return sorted(rows)


def _list_page(
    path: str, key: str, role: str | None, query: str | None, compact: bool, depth: int, offset: int, end: int | None
) -> dict[str, Any]:
    """Return either a stable page of tools or a plain name-to-summary dictionary."""
    catalog = _catalog()
    nodes = catalog["nodes"]
    registrations = key == "registry" or key.startswith("registry/")
    if registrations:
        if role not in (None, "all", "registration"):
            raise ValueError("Select a registry group by path or use the api index for API roles")
        rows = sorted(
            (k, k)
            for k in _descendants(nodes, key)
            if nodes[k]["kind"] == "registration"
            and (
                not query
                or query.casefold() in " ".join([k, nodes[k]["summary"], *nodes[k].get("keywords", ())]).casefold()
            )
        )
    else:
        rows = _listing(path, key, role, query)
    items = rows[offset:end]
    if compact:
        return {name: nodes[k]["summary"] if depth else nodes[k].get("role", "registration") for name, k in items}
    result = {
        "schema_version": catalog["schema_version"],
        "package_version": catalog["package_version"],
        "path": key or "api",
        "kind": "index",
        "title": "Registered operations" if registrations else "API selection",
        "lang": "en",
        "level": f"L{depth}",
        "total": len(rows),
        "children": [
            {
                "path": name,
                "kind": nodes[k]["kind"],
                "role": nodes[k].get("role", "registration"),
                **({"summary": nodes[k]["summary"]} if depth else {}),
            }
            for name, k in items
        ],
    }
    if end is not None and end < len(rows):
        result["next_offset"] = end
    return result


def _child(nodes: dict[str, Any], key: str, owner: str | None, depth: int) -> dict[str, Any]:
    """Give a useful selection label without attaching a signature or a contract."""
    target = nodes[key]
    title = target["title"]
    if owner is not None and target.get("visibility") == "member":
        receiver = owner + "." + title.rsplit(".", 1)[-1]
        if _catalog()["aliases"].get(receiver) == key:
            key = title = receiver
    item = {"path": key, "title": title, "kind": target["kind"]}
    if target["kind"] == "api":
        item["role"] = target["role"]
    if depth and target.get("summary"):
        item["summary"] = target["summary"]
    if "goal" in target:
        item.update(goal=target["goal"], sources=[nodes[r]["details"]["source"] for r in target["children"]])
    if target["kind"] == "route":
        item.update({k: target["details"][k] for k in ("goal", "source", "action")})
        if depth:
            item["entry"] = target["details"]["entry"]
    return item


def _level_text(node: dict[str, Any], api: dict[str, Any], depth: int) -> str:
    """Build just the requested slice, never transclude an entire guide."""
    details = node.get("details", {}) if node["kind"] == "route" else {}
    sections = api.get("sections", {})
    parts: list[str] = []
    headings: tuple[str, ...]
    if depth == 2:
        headings = ("Parameters", "Returns", "Yields", "Attributes", "Raises")
        if node["kind"] == "route":
            # The upstream data and checks are already structured in details.
            headings = ("Returns", "Yields", "Attributes")
    elif depth == 3:
        headings = ("Description", "Notes", "Warnings", "References")
        if details.get("scope"):
            parts.append("Scope\n" + details["scope"])
    elif depth == 4:
        headings = ("See Also", "Examples")
        if details.get("how"):
            parts.append("Composition\n" + details["how"])
        for label in ("Example", "Workflow"):
            example = node.get("sections", {}).get(label)
            if example:
                parts.append(label + "\n" + example)
                headings = ("See Also",)
    else:
        headings = ("Implementation", "Notes", "Warnings", "See Also")
        if api.get("implemented_by"):
            parts.append("Implementation\n" + api["implemented_by"])
        if node.get("advance_when"):
            parts.append("Extension\n" + node["advance_when"])
    for heading in headings:
        if sections.get(heading):
            parts.append(heading + "\n" + sections[heading])
    return "\n\n".join(parts)


def _implementation(result: dict[str, Any], node: dict[str, Any], api: dict[str, Any], body: str) -> str:
    """Identify the actual implementation and link role-specific extension material."""
    catalog = _catalog()
    references = list(node.get("references", []))
    if api["kind"] == "api":
        result["implementation"] = api["implemented_by"]
        guide = "docs/agent/implementation.md"
        references.extend([guide, "compose", "derive", "calculator", "native"])
        advice = catalog["nodes"][guide]["sections"].get(api["role"])
        if advice:
            body += "\n\nExtension\n" + advice
    elif node["kind"] == "matrix":
        body = catalog["nodes"]["docs/agent/matrices.md"]["sections"]["Extension"]
    elif node["kind"] == "registration":
        guide = "pynbodyext/calculate/bins/README.md"
        references.extend(["derive", guide, "registry"])
        body = "Extension\n" + catalog["nodes"][guide]["sections"]["Add a measurement or postprocessor"]
    result["references"] = list(dict.fromkeys(references))
    return body


def _detail(result: dict[str, Any], node: dict[str, Any], depth: int, start: int, max_chars: int) -> None:
    """Follow the chosen entry for contract, science, examples or extension notes."""
    from copy import deepcopy

    catalog = _catalog()
    detail = node.get("details", {})
    entry = detail.get("entry") if isinstance(detail, dict) else None
    api = catalog["nodes"][catalog["aliases"][entry]] if entry else node
    if (
        node["kind"] == "registration"
        and node.get("children")
        and (depth == 5 or (depth >= 3 and "section_owner" in node))
    ):
        api = catalog["nodes"][node["children"][0]]
        result["entry"] = api["title"]
    if depth == 2:
        if node["kind"] == "action" and detail:
            # The representative API has its own contract. Do not generalize its parameters.
            result["details"] = deepcopy(detail)
            return
        if api.get("annotations"):
            result["annotations"] = dict(api["annotations"])
        if "signature" in api:
            result["signature"] = api["signature"]
        if "details" in node:
            inputs = (
                {k: v for k, v in detail.items() if k not in ("scope", "how")} if isinstance(detail, dict) else detail
            )
            result["details"] = deepcopy(inputs)
    if result.get("assessment", {}).get("status") == "blocked":
        return
    if depth in (3, 4) and api.get("visibility") == "member":
        api = _member_material(api, result, depth)
    body = _level_text(node, api, depth)
    if node["kind"] == "registration" and isinstance(detail, dict):
        if depth == 3 and detail.get("pattern_speed_requires"):
            body += "\n\nWith pattern_speed=True require " + ", ".join(detail["pattern_speed_requires"]) + "."
        if depth == 5 and detail.get("module"):
            result["module"] = detail["module"]
    if depth == 5:
        body = _implementation(result, node, api, body)
    if body:
        result["content"] = body[start : start + max_chars]
        if start + max_chars < len(body):
            result["next_start"] = start + max_chars
    elif "details" not in result and not (depth == 2 and (result.get("signature") or result.get("annotations"))):
        result["unavailable"] = _LEVELS[depth]
    if api.get("visibility") == "member":
        owner = result.get("title", api["title"]).rpartition(".")[0]
        if owner in catalog["aliases"]:
            result["owner"] = owner


def _overview(result: dict[str, Any], node: dict[str, Any], depth: int) -> None:
    """Return navigation labels with no details from later levels."""
    from copy import deepcopy

    keys: tuple[str, ...] = ("role", "visibility", "matrix", "goal")
    if depth:
        keys += ("hint", "summary", "documentation", "references", "next", "advance_when")
        result["sections"] = [*node.get("sections", {}), *node.get("section_links", {})]
        if node.get("visibility") == "member":
            if not any(s in result["sections"] for s in ("Description", "Notes")):
                result["sections"].append("Notes")
            if "Examples" not in result["sections"]:
                result["sections"].append("Examples")
        if node["kind"] == "route":
            result["sections"].insert(0, "Inputs")
            result["entry"] = node["details"]["entry"]
    for key in keys:
        if key in node:
            result[key] = deepcopy(node[key])


def _validate_pages(limit: int | None, offset: int, start: int, max_chars: int) -> None:
    if limit is not None and (type(limit) is not int or not 1 <= limit <= 100):
        raise ValueError("Use limit 1..100 or None for the entire selection")
    if any(type(value) is not int for value in (offset, max_chars, start)):
        raise ValueError("Page sizes and offsets must be integers")
    if not (1 <= max_chars <= 16000 and offset >= 0 and start >= 0):
        raise ValueError("Expected max_chars 1..16000 and nonnegative offsets")


def _browse(
    result: dict[str, Any],
    node: dict[str, Any],
    depth: int,
    choices: list[str] | None,
    assessment: dict[str, Any] | None,
    fields: list[str] | tuple[str, ...] | None,
    checks: dict[str, bool] | None,
    query: str | None,
    routes: bool,
    start: int,
    max_chars: int,
) -> list[str]:
    nodes = _catalog()["nodes"]
    key = result["path"]
    if query is not None:
        keys = _route_search(nodes, key, query) if routes else _search(nodes, key, query.strip().casefold())
        result.update(kind="search", query=query)
        if routes:
            result["assessment"] = {"status": "choose" if keys else "unlisted"}
            if not keys:
                result["hint"] = "Try fewer words or browse measure. No match does not establish a capability gap."
        return keys
    if depth < 2 or (depth == 2 and node["kind"] not in {"route", "api", "registration"}):
        _overview(result, node, depth)
    if assessment is not None:
        result["assessment"] = assessment
    if depth >= 2:
        if depth == 2 and node["kind"] == "route":
            result["assessment"] = _assessment(node["details"], fields, checks)
        _detail(result, node, depth, start, max_chars)
        if depth > 2 or node["kind"] in {"route", "api", "registration"}:
            return []
        if node["kind"] == "action" and "details" in node:
            target = _catalog()["aliases"][node["details"]["entry"]]
            return [target] if target in node["children"] else []
    if choices is not None:
        return choices
    return node.get("children", [])


def _api_alias(catalog: dict[str, Any], path: str) -> str:
    """Accept public aliases after api/ while preserving shared canonical member keys."""
    if isinstance(path, str) and path.startswith("api/") and path not in catalog["nodes"]:
        alias = path[4:]
        if alias in catalog["aliases"]:
            return alias
    return path


def disclose(
    path: str = "",
    *,
    level: str | int | None = None,
    listing: bool = False,
    role: str | None = None,
    compact: bool = False,
    query: str | None = None,
    routes: bool = False,
    section: str | None = None,
    goal: str | None = None,
    source: str | None = None,
    fields: list[str] | tuple[str, ...] | None = None,
    checks: dict[str, bool] | None = None,
    lang: str = "en",
    limit: int | None = 12,
    offset: int = 0,
    max_chars: int = 4000,
    start: int = 0,
) -> dict[str, Any]:
    """Browse analysis tasks, API contracts, registered operations and examples without executing them.

    Parameters
    ----------
    path : str
        Empty for the five actions, a returned path or a qualified Python name.
    level : int or str, optional
        L0 names, default L1 summary, L2 contract, L3 science, L4 examples
        or L5 implementation. Use a number, L label or lowercase name.
        Each level reads its own material. Supplying evidence implies L2.
    listing : bool
        List API definitions under a module, subject or family. Automatic
        for the api index, role filtering and compact dictionaries.
    role : str, optional
        Filter by role, such as measurement or postprocessor. The class
        group includes all public classes. Use method, property or member
        for audited members, or all to include members with public tools.
    compact : bool
        Return just a dictionary of qualified names to summaries at L1
        or names to roles at L0. For registry branches the keys are
        registration paths. Pagination applies before conversion.
    query : str, optional
        Search names, summaries and topics globally or below path, case insensitively.
    routes : bool, default False
        With query, rank only measurement paths using words in the quantity,
        input names and scientific prerequisites. Use English terms.
        A match is a candidate and makes no claim about data availability.
    section : str, optional
        Read one heading from the selected node. APIs also accept the route
        headings Example, Definition, Inputs, Output and Composition for the
        corresponding docstring sections. Check source_section for the original.
    goal, source : str, optional
        Exact identifiers from a family matrix. Omit the source to compare
        alternatives, or supply just a source to list compatible goals.
        Without a path, an exact pair must be unique to open a route.
        Otherwise choose among the returned matches before declaring inputs.
    fields : list or tuple of str, optional
        Known available input names for one route, including required arguments.
        Omission leaves availability unknown. An empty list declares none.
    checks : dict of str to bool, optional
        Confirm or reject named scientific prerequisites on the chosen route.
        An omitted check remains unknown. Keep evidence separate from section reads.
    lang : {'en'}
        Only English is available in the installed catalogue.
    limit : int or None
        Page size from 1 to 100, or None for all matching definitions.
    offset : int
        Zero-based starting row.
    max_chars, start : int
        Text page size (1 to 16000 characters) and zero-based character offset.

    Returns
    -------
    dict
        JSON-compatible copy. Follow children and references by path. Continue with
        next_offset or next_start when present. A matrix offers goal and source
        choices. A route describes scope, inputs, checks and any upstream steps.
        Its assessment compares declarations only. Even a ready result requires
        independent scientific verification.

    Raises
    ------
    KeyError
        Unknown path or section.
    ValueError
        Invalid language, page, evidence, selector or combination of options.

    Notes
    -----
    The catalogue describes the installed release and default registrations.
    The caller verifies the data, frame, scientific assumptions and performance
    evidence before choosing any action. No returned code is evaluated.

    Examples
    --------
    >>> from pynbodyext import disclose
    >>> disclose()["children"][0]["path"]
    'measure'
    >>> disclose("measure/bars/window/stars", level=2)["details"]["requires"]
    ['pos', 'mass', 'vel']
    >>> notes = disclose("pynbodyext.properties.DehnenBar", section="Notes")
    >>> disclose("measure/gas/flows", section="Definition")["entry"]
    'pynbodyext.properties.RadialMassFlux'
    >>> workflow = disclose("measure/gas", section="Workflow")
    >>> flow = disclose("measure/gas/flows", goal="shell_flux", source="particles", fields=["pos", "mass"])
    >>> assert "vel" in flow["assessment"]["missing"]
    >>> hits = disclose(query="periodic velocity spectrum", routes=True, limit=3)
    >>> route = disclose(hits["children"][0]["path"], level=2)
    >>> route["assessment"]["status"]
    'verify'
    >>> tools = disclose("measure/gas/flows", compact=True)
    >>> tools["pynbodyext.properties.RadialMassFlux"].startswith("Measure")
    True
    """
    if lang != "en":
        raise ValueError("Only English is available. Omit lang or use 'en'")
    if any(type(value) is not bool for value in (routes, listing, compact)):
        raise ValueError("routes, listing and compact must be booleans")
    _validate_pages(limit, offset, start, max_chars)
    evidence = fields is not None or checks is not None
    depth = _depth(level, evidence)
    if routes and not query:
        raise ValueError("For routes=True provide a query")
    if query is not None and (not isinstance(query, str) or not query.strip() or section is not None or depth > 1):
        raise ValueError("Use a nonempty query at L0 or L1 separately from section or evidence")
    if section is not None and not isinstance(section, str):
        raise ValueError("Use a section name from the overview")
    if section is not None and (level is not None or evidence):
        raise ValueError("Read a section separately from level, fields and checks")
    if query is not None and (goal is not None or source is not None):
        raise ValueError("Search and input selection are separate operations")
    catalog = _catalog()
    nodes = catalog["nodes"]
    path = _api_alias(catalog, path)
    key = catalog["aliases"].get(path, path)
    if key not in nodes:
        raise KeyError(f"Unknown disclosure path {path!r}. Try disclose(query=...)")
    end = offset + limit if limit is not None else None
    if listing or compact or role is not None or (key == "api" and query is None):
        if depth > 1 or routes or goal is not None or source is not None or section is not None:
            raise ValueError("List tools at L0 or L1, then open one path for details")
        return _list_page(path, key, role, query, compact, depth, offset, end)
    key, choices, assessment = _choice(nodes, key, goal, source)
    node = nodes[key]
    if evidence and (depth != 2 or (node["kind"] != "route" and assessment is None)):
        raise ValueError("Provide fields and checks on the L2 route contract")
    if evidence and assessment is not None and assessment["status"] == "choose":
        raise ValueError("Choose a goal and source before declaring inputs")
    result: dict[str, Any] = {"path": key, "kind": node["kind"], "lang": "en"}
    if section is None and query is None and depth < 2:
        result.update(
            schema_version=catalog["schema_version"], package_version=catalog["package_version"], title=node["title"]
        )
    if node.get("visibility") == "member":
        result["title"] = node["title"] if path == key else path
    if section is not None:
        if assessment is not None and (source is not None or goal is not None):
            raise ValueError("Select a supported route before reading a section")
        return _section(result, node, section, start, max_chars)

    result["level"] = f"L{depth}"
    keys = _browse(result, node, depth, choices, assessment, fields, checks, query, routes, start, max_chars)
    if depth > 2 or (depth == 2 and not keys and node["kind"] != "action"):
        return result
    result["total"] = len(keys)
    owner = node["owner"] if node["kind"] == "members" else None
    result["children"] = [_child(nodes, child, owner, depth) for child in keys[offset:end]]
    if end is not None and end < len(keys):
        result["next_offset"] = end
    return result
