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


def _search(nodes: dict[str, Any], path: str, query: str) -> list[str]:
    """Rank exact names and curated terms ahead of partial names and summaries."""
    if path:
        pending = [path]
        candidates = set()
        while pending:
            key = pending.pop()
            if key not in candidates:
                candidates.add(key)
                pending.extend(nodes[key].get("children", ()))
    else:
        candidates = set(nodes)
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


def _section(
    result: dict[str, Any], node: dict[str, Any], section: str, start: int, max_chars: int
) -> dict[str, Any]:
    """Read one heading locally or follow its link to the canonical English API."""
    key = result["path"]
    view = node.get(result["lang"], node)
    sections = view.get("sections", {})
    links = node.get("section_links", {})
    if section in links:
        # Topic pages reference the same English sections as the audited API.
        entry = node["details"]["entry"]
        catalog = _catalog()
        target = catalog["nodes"][catalog["aliases"][entry]]
        body = target["sections"][links[section]]
        result.update(lang="en", entry=entry, source_section=links[section])
    elif section in sections:
        body = sections[section]
    else:
        raise KeyError(f"Unknown section {section!r} for {key!r}. Choose from {[*sections, *links]}")
    end = start + max_chars
    result.update(section=section, content=body[start:end])
    if end < len(body):
        result["next_start"] = end
    return result


def disclose(
    path: str = "",
    *,
    query: str | None = None,
    section: str | None = None,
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
    section : str, optional
        Read one exact heading from the selected node instead of its overview.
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
        next_offset or next_start when present. Missing documentation stays missing.

    Raises
    ------
    KeyError
        Unknown path or section.
    ValueError
        Unsupported language, invalid page or conflicting query and section.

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
    """
    from copy import deepcopy

    if lang not in ("en", "zh-CN"):
        raise ValueError("lang must be 'en' or 'zh-CN'")
    if any(type(value) is not int for value in (limit, offset, max_chars, start)):
        raise ValueError("Page sizes and offsets must be integers")
    if not (1 <= limit <= 100 and 1 <= max_chars <= 16000 and offset >= 0 and start >= 0):
        raise ValueError("Expected limit 1..100, max_chars 1..16000 and nonnegative offsets")
    if query is not None and (not query.strip() or section is not None):
        raise ValueError("Use a nonempty query or a section separately")
    catalog = _catalog()
    nodes = catalog["nodes"]
    key = catalog["aliases"].get(path, path)
    if key not in nodes:
        raise KeyError(f"Unknown disclosure path {path!r}. Try disclose(query=...)")
    node = nodes[key]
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
        return _section(result, node, section, start, max_chars)

    if query is None:
        keys = node.get("children", [])
        result["sections"] = [*view.get("sections", {}), *node.get("section_links", {})]
        for field in (
            "summary",
            "role",
            "visibility",
            "signature",
            "documentation",
            "details",
            "references",
            "next",
            "advance_when",
        ):
            if field in node:
                result[field] = deepcopy(view.get(field, node[field]))
    else:
        keys = _search(nodes, key, query.strip().casefold())
        result.update(kind="search", query=query)
    result["total"] = len(keys)
    result["children"] = []
    for child in keys[offset : offset + limit]:
        child_path = child
        target = nodes[child]
        title = target.get(lang, target)["title"]
        if node["kind"] == "members" and target.get("visibility") == "member":
            receiver = node["owner"] + "." + title.rsplit(".", 1)[-1]
            if catalog["aliases"].get(receiver) == child:
                child_path = title = receiver
        result["children"].append({"path": child_path, "title": title, "kind": target["kind"]})
    if offset + limit < len(keys):
        result["next_offset"] = offset + limit
    return result
