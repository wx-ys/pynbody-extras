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
    if catalog["schema_version"] != 1:
        raise ValueError("Unsupported disclosure schema")
    return catalog


def _descendants(nodes: dict[str, Any], path: str) -> set[str]:
    """Follow actual links, including pilot routes shared by multiple branches."""
    pending = [path]
    found = set()
    while pending:
        key = pending.pop()
        if key not in found:
            found.add(key)
            pending.extend(nodes[key].get("children", ()))
    return found


def _terms(text: str) -> set[str]:
    """Split identifiers and index overlapping Han pairs without a dictionary."""
    import re

    separated = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    words = set(re.findall(r"[a-z][a-z0-9]*", separated.casefold()))
    words.update(re.findall(r"[a-z][a-z0-9]*", text.casefold()))
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        words.update(run[i : i + 2] for i in range(len(run) - 1))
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
        views = (node, node["zh-CN"])
        context = [*route["via"], *node.get("keywords", [])]
        labels = [route["goal"], route["entry"].rsplit(".", 1)[1]]
        inputs = [route["source"], *route["requires"], api["summary"]]
        for view in views:
            labels.append(view["title"])
            detail = view["details"]
            context.extend([detail["scope"], detail.get("how", ""), *detail["checks"].values()])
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
        terms = (
            node["title"],
            node.get("zh-CN", {}).get("title", ""),
            key,
            node["title"].rsplit(".", 1)[-1],
            *node.get("keywords", ()),
        )
        names = [name.casefold() for name in terms]
        sections = node.get("sections", {})
        if node["kind"] == "topic":
            names.append(key.rsplit("/", 1)[-1])
        if node["kind"] == "guide":
            names.append(key.rsplit("/", 1)[-1].removesuffix(".md").replace("_", " ").casefold())
            names.extend(s.casefold() for s in (*sections, *node.get("zh-CN", {}).get("sections", {})))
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


def _sections(node: dict[str, Any], view: dict[str, Any]) -> dict[str, str]:
    """Show the initial inputs separately from the final operation's arguments."""
    sections: dict[str, str] = view.get("sections", node.get("sections", {}))
    if node["kind"] != "route":
        return sections
    route = view["details"]
    names = ", ".join(route["requires"])
    checks = [f"- {key}: {text}" for key, text in route["checks"].items()]
    return {"Inputs": "\n".join([names, *checks]), **sections}


def _section(result: dict[str, Any], node: dict[str, Any], section: str, start: int, max_chars: int) -> dict[str, Any]:
    """Read one heading locally or follow a link to its API or guide."""
    key = result["path"]
    view = node.get(result["lang"], node)
    sections = _sections(node, view)
    links = view.get("section_links", node.get("section_links", {}))
    heading = section
    if node["kind"] == "api" and section not in sections:
        aliases = {
            "Example": "Examples",
            "Definition": "Notes",
            "Output": "Returns" if "Returns" in sections else "Yields",
            "Inputs": "Parameters",
            "Composition": "See Also",
        }
        heading = aliases.get(section, section)
    if section in links:
        # Route sections link to English API text. A matrix links to its bilingual guide.
        entry = node.get("section_owner") or node["details"]["entry"]
        catalog = _catalog()
        target = catalog["nodes"][catalog["aliases"].get(entry, entry)]
        language = result["lang"] if result["lang"] in target else "en"
        body = target.get(language, target)["sections"][links[section]]
        result.update(lang=language, entry=entry, source_section=links[section])
    elif heading in sections:
        body = sections[heading]
        if heading != section:
            result["source_section"] = heading
        if heading in node.get("sections", {}) and heading not in view.get("sections", {}):
            result["lang"] = "en"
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


def _child(nodes: dict[str, Any], key: str, lang: str, owner: str | None, *, include_inputs: bool) -> dict[str, Any]:
    """Show only the identifiers needed to select the next level."""
    target = nodes[key]
    title = target.get(lang, target)["title"]
    if owner is not None and target.get("visibility") == "member":
        receiver = owner + "." + title.rsplit(".", 1)[-1]
        if _catalog()["aliases"].get(receiver) == key:
            key = title = receiver
    item = {"path": key, "title": title, "kind": target["kind"]}
    if "goal" in target:
        item.update(goal=target["goal"], sources=[nodes[r]["details"]["source"] for r in target["children"]])
    if target["kind"] == "route":
        item.update({k: target["details"][k] for k in ("goal", "source", "action")})
        if include_inputs:
            item["requires"] = list(target["details"]["requires"])
    return item


def _overview(
    result: dict[str, Any],
    node: dict[str, Any],
    view: dict[str, Any],
    assessment: dict[str, Any] | None,
    fields: list[str] | tuple[str, ...] | None,
    checks: dict[str, bool] | None,
) -> None:
    """Copy public metadata without embedding full sections or API records."""
    from copy import deepcopy

    catalog = _catalog()
    nodes = catalog["nodes"]
    if node["kind"] == "route":
        result["assessment"] = _assessment(node["details"], fields, checks)
        result["signature"] = nodes[catalog["aliases"][node["details"]["entry"]]]["signature"]
    elif assessment is not None:
        result["assessment"] = assessment
    result["sections"] = [*_sections(node, view), *node.get("section_links", {})]
    for field in (
        "hint",
        "summary",
        "role",
        "visibility",
        "signature",
        "documentation",
        "details",
        "references",
        "next",
        "advance_when",
        "matrix",
        "goal",
    ):
        if field in node:
            result[field] = deepcopy(view.get(field, node[field]))


def disclose(
    path: str = "",
    *,
    query: str | None = None,
    routes: bool = False,
    section: str | None = None,
    goal: str | None = None,
    source: str | None = None,
    fields: list[str] | tuple[str, ...] | None = None,
    checks: dict[str, bool] | None = None,
    lang: str = "en",
    limit: int = 12,
    offset: int = 0,
    max_chars: int = 4000,
    start: int = 0,
) -> dict[str, Any]:
    """Browse analysis tasks, API contracts, registered operations and examples without executing them.

    Parameters
    ----------
    path : str
        Empty for the five actions, a returned path or a qualified Python name.
    query : str, optional
        Search names, summaries and topics globally or below path, case insensitively.
    routes : bool, default False
        With query, rank only measurement paths using words in the quantity,
        input names and scientific prerequisites. Search both languages.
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
    lang : {'en', 'zh-CN'}
        Preferred language. The response reports the actual language after fallback.
    limit, offset : int
        Number of children (1 to 100) and zero-based offset.
    max_chars, start : int
        Section page size (1 to 16000 characters) and zero-based character offset.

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
    >>> disclose("measure/bars/window/stars")["details"]["requires"]
    ['pos', 'mass', 'vel']
    >>> notes = disclose("pynbodyext.properties.DehnenBar", section="Notes")
    >>> disclose("measure/gas/flows", section="Definition")["entry"]
    'pynbodyext.properties.RadialMassFlux'
    >>> workflow = disclose("measure/gas", section="Workflow", lang="zh-CN")
    >>> flow = disclose("measure/gas/flows", goal="shell_flux", source="particles", fields=["pos", "mass"])
    >>> assert "vel" in flow["assessment"]["missing"]
    >>> hits = disclose(query="periodic velocity spectrum", routes=True, limit=3)
    >>> route = disclose(hits["children"][0]["path"])
    >>> route["assessment"]["status"]
    'verify'
    """
    if lang not in ("en", "zh-CN"):
        raise ValueError("lang must be 'en' or 'zh-CN'")
    if any(type(value) is not int for value in (limit, offset, max_chars, start)):
        raise ValueError("Page sizes and offsets must be integers")
    if not (1 <= limit <= 100 and 1 <= max_chars <= 16000 and offset >= 0 and start >= 0):
        raise ValueError("Expected limit 1..100, max_chars 1..16000 and nonnegative offsets")
    if type(routes) is not bool or (routes and query is None):
        raise ValueError("routes must be a boolean. For routes=True provide a query")
    if query is not None and (not isinstance(query, str) or not query.strip() or section is not None):
        raise ValueError("Use a nonempty query or a section separately")
    catalog = _catalog()
    nodes = catalog["nodes"]
    key = catalog["aliases"].get(path, path)
    if key not in nodes:
        raise KeyError(f"Unknown disclosure path {path!r}. Try disclose(query=...)")
    evidence = fields is not None or checks is not None
    if query is not None and (goal is not None or source is not None or evidence):
        raise ValueError("Search and input selection are separate operations")
    key, choices, assessment = _choice(nodes, key, goal, source)
    node = nodes[key]
    if evidence and (section is not None or (node["kind"] != "route" and assessment is None)):
        raise ValueError("Pass fields/checks only on a route overview. Omit both when reading section text")
    if evidence and assessment is not None and assessment["status"] == "choose":
        raise ValueError("Choose a goal and source before declaring inputs")
    locale = lang if lang in node else "en"
    view = node.get(locale, node)
    result = {
        "schema_version": catalog["schema_version"],
        "package_version": catalog["package_version"],
        "path": key,
        "kind": node["kind"],
        "title": view["title"],
        "lang": locale,
    }
    if node.get("visibility") == "member" and path != key:
        result["title"] = path
    if section is not None:
        if assessment is not None and (source is not None or goal is not None):
            raise ValueError("Select a supported route before reading a section")
        return _section(result, node, section, start, max_chars)

    if query is None:
        _overview(result, node, view, assessment, fields, checks)
        keys = choices if choices is not None else node.get("children", [])
    else:
        if routes:
            keys = _route_search(nodes, key, query)
            result["assessment"] = {"status": "choose" if keys else "unlisted"}
            if not keys:
                result["hint"] = (
                    "缩短查询词或浏览 measure。无匹配不能证明缺少功能。"
                    if lang == "zh-CN"
                    else "Try fewer words or browse measure. No match does not establish a capability gap."
                )
        else:
            keys = _search(nodes, key, query.strip().casefold())
        result.update(kind="search", query=query)
    result["total"] = len(keys)
    owner = node["owner"] if node["kind"] == "members" else None
    result["children"] = [
        _child(nodes, child, lang, owner, include_inputs=routes) for child in keys[offset : offset + limit]
    ]
    if offset + limit < len(keys):
        result["next_offset"] = offset + limit
    return result
