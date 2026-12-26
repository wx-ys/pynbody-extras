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
    if catalog["schema_version"] != 3:
        raise ValueError("Unsupported disclosure schema")
    return catalog


def _descendants(nodes: dict[str, Any], path: str) -> set[str]:
    """Collect reachable API definitions once."""
    pending = [path]
    found = set()
    while pending:
        key = pending.pop()
        if key not in found:
            found.add(key)
            pending.extend(nodes[key].get("children", ()))
    return found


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
    sections = node.get("sections", {})
    aliases = {}
    if node["kind"] in {"api", "registration"}:
        aliases = {
            "Example": "Examples",
            "Definition": "Notes" if "Notes" in sections else "Description",
            "Output": "Returns" if "Returns" in sections else "Yields",
            "Inputs": "Parameters",
            "Composition": "See Also",
        }
    labels = set(sections) | set(aliases)
    if section not in labels:
        matches = [name for name in labels if name.casefold() == section.casefold()]
        if len(matches) == 1:
            section = matches[0]
    heading = section if section in sections else aliases.get(section, section)
    if heading in sections:
        body = sections[heading]
        if heading != section:
            result["source_section"] = heading
    else:
        raise KeyError(f"Unknown section {section!r} for {key!r}. Choose from {[*sections]}")
    end = start + max_chars
    result.update(section=section, content=body[start:end])
    if end < len(body):
        result["next_start"] = end
    return result


_LEVELS = ("names", "summary", "contract", "science", "examples", "implementation")
_NON_TOOLS = {"module", "value", "type-alias"}


def _depth(level: str | int | None) -> int:
    if level is None:
        return 1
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
    scope = None if key in ("", "api", "api/pynbodyext") else _descendants(nodes, key)
    owner = nodes[key].get("owner") if key else None
    if key in tools and nodes[key]["visibility"] == "export":
        owner = path if path in tools[key] else nodes[key]["title"]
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
        if query and query.casefold() not in " ".join((name, node["summary"], *names)).casefold():
            continue
        rows.append((name, candidate))
    return sorted(rows)


def _list_page(
    path: str,
    key: str,
    role: str | None,
    query: str | None,
    compact: bool,
    depth: int,
    offset: int,
    end: int | None,
    include_hidden: bool,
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
            and (include_hidden or not nodes[k].get("hidden"))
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
    return item


def _validate_pages(limit: int | None, offset: int, start: int, max_chars: int) -> None:
    if limit is not None and (type(limit) is not int or not 1 <= limit <= 100):
        raise ValueError("Use limit 1..100 or None for the entire selection")
    if any(type(value) is not int for value in (offset, max_chars, start)):
        raise ValueError("Page sizes and offsets must be integers")
    if not (1 <= max_chars <= 16000 and offset >= 0 and start >= 0):
        raise ValueError("Expected max_chars 1..16000 and nonnegative offsets")


def _api_alias(catalog: dict[str, Any], path: str) -> str:
    """Accept public aliases after api/ while preserving shared canonical member keys."""
    if isinstance(path, str) and path.startswith("api/") and path not in catalog["nodes"]:
        alias = path[4:]
        if alias in catalog["aliases"]:
            return alias
    return path


def _matches_geometry(info: dict[str, Any], axes: tuple[str, ...] | list[str]) -> bool:
    """Check declared physical axes, without inspecting data or invoking predicates."""
    if info["ndim"] is not None and info["ndim"] != len(axes):
        return False
    if info["axis"] and (len(axes) != 1 or axes[0] not in info["axis"]):
        return False
    return not info["coordinates"] or list(axes) in info["coordinates"]


def _flat(
    kind: str | None,
    system: str | None,
    query: str | None,
    axes: list[str] | tuple[str, ...] | None,
    include_hidden: bool,
    compact: bool,
    depth: int,
    offset: int,
    end: int | None,
) -> dict[str, Any] | list[str]:
    catalog = _catalog()
    nodes, tools = catalog["nodes"], catalog["tools"]
    if axes is not None:
        if not isinstance(axes, (tuple, list)) or not axes or not all(isinstance(x, str) and x.strip() for x in axes):
            raise ValueError("Use a sequence of physical axis names, e.g. ('rxy',)")
        if kind not in (None, "derived") or system not in (None, "binnd"):
            raise ValueError("Geometry filtering is only defined for derived columns")
        kind = "derived"
    for field, selector in (("tool_kind", kind), ("system", system)):
        if selector is not None:
            options = {nodes[k][field] for k in tools.values()}
            if not isinstance(selector, str) or selector not in options:
                raise ValueError(f"Unknown {field}. Choose from {sorted(options)}")
    matches = []
    for identity, key in tools.items():
        node = nodes[key]
        if kind and node["tool_kind"] != kind or system and node["system"] != system:
            continue
        if not include_hidden and node.get("hidden"):
            continue
        if axes is not None and not _matches_geometry(node["details"], axes):
            continue
        if query:
            api = nodes.get(node.get("api"), node)
            words = (
                identity,
                *node.get("shortcuts", ()),
                node["summary"],
                api["title"],
                api["sections"].get("Aliases", ""),
            )
            if query.casefold() not in " ".join(words).casefold():
                continue
        matches.append(identity)
    page = matches[offset:end]
    items = {i: nodes[tools[i]]["summary"] for i in page} if depth else page
    if compact:
        return items
    return {
        "items": items,
        "total": len(matches),
        "next_offset": end if end is not None and end < len(matches) else None,
        "schema_version": catalog["schema_version"],
        "package_version": catalog["package_version"],
    }


def _resolve(catalog: dict[str, Any], path: str) -> str:
    name = catalog["shortcuts"].get(path, path)
    if name in catalog["tools"]:
        return str(catalog["tools"][name])
    key = catalog["aliases"].get(name, name)
    if key in catalog["nodes"]:
        return str(key)
    choices = catalog["choices"].get(name, ())
    if len(choices) == 1:
        return str(catalog["tools"][choices[0]])
    if choices:
        raise KeyError(f"Ambiguous {path!r}. Choose from {sorted(choices)}")
    raise KeyError(f"Unknown disclosure path {path!r}. Try disclose(query=...)")


def _detail(result: dict[str, Any], node: dict[str, Any], depth: int, start: int, max_chars: int) -> None:
    """Provide only this level's contract, definition, examples or implementation."""
    from copy import deepcopy

    catalog = _catalog()
    if node.get("visibility") == "member":
        owner = result["title"].rpartition(".")[0]
        if owner in catalog["aliases"]:
            result["owner"] = owner
        if depth in (3, 4):
            node = _member_material(node, result, depth)
        result.pop("title", None)
    headings = catalog["levels"][result["level"]]
    sections = node.get("sections", {})
    parts = [h + "\n" + sections[h] for h in headings if sections.get(h)]
    if depth == 2:
        for field in ("signature", "annotations", "details"):
            if field in node:
                result[field] = deepcopy(node[field])
        if node.get("api"):
            result["entry"] = catalog["nodes"][node["api"]]["title"]
        elif node["kind"] == "api":
            result["entry"] = (
                node["title"] if "owner" not in result else result["owner"] + "." + node["title"].rsplit(".", 1)[-1]
            )
    if depth == 3 and isinstance(node.get("details"), dict):
        for flag, names in node["details"].get("conditional_requires", {}).items():
            parts.append(f"With {flag}=True also require {', '.join(names)}.")
    if depth == 5:
        implementation = node.get("implemented_by")
        if implementation:
            result.update(implementation=implementation, file=node["file"], line=node["line"])
            parts.insert(0, "Implementation\n" + implementation)
        api = catalog["nodes"].get(node.get("api"), node)
        result["aliases"] = api.get("sections", {}).get("Aliases", "").splitlines() + node.get("shortcuts", [])
        if node["kind"] == "api":
            guide = "docs/agent/implementation.md"
            advice = catalog["nodes"][guide]["sections"].get(node["role"])
            if advice:
                parts.append("Extension\n" + advice)
        else:
            info = node.get("details")
            if isinstance(info, dict) and "module" in info:
                result["module"] = info["module"]
            guide = "pynbodyext/extensions/README.md"
        result["references"] = [guide]
    if parts:
        body = "\n\n".join(parts)
        result["content"] = body[start : start + max_chars]
        if start + max_chars < len(body):
            result["next_start"] = start + max_chars
    elif not any(k in result for k in ("signature", "details", "annotations")):
        result["unavailable"] = _LEVELS[depth]


def _read(
    path: str,
    key: str,
    depth: int,
    section: str | None,
    query: str | None,
    start: int,
    max_chars: int,
    offset: int,
    end: int | None,
) -> dict[str, Any]:
    catalog = _catalog()
    nodes = catalog["nodes"]
    node = nodes[key]
    result: dict[str, Any] = {"path": key, "kind": node.get("tool_kind", node["kind"]), "lang": "en"}
    if "id" in node:
        result.update(id=node["id"], system=node["system"])
    if node.get("visibility") == "member":
        result["title"] = node["title"] if path == key else path
    if section is not None:
        return _section(result, node, section, start, max_chars)
    result["level"] = f"L{depth}"
    if depth >= 2:
        _detail(result, node, depth, start, max_chars)
        return result
    result.update(schema_version=catalog["schema_version"], package_version=catalog["package_version"])
    result.setdefault("title", node["title"])
    for field in ("role", "visibility"):
        if field in node:
            result[field] = node[field]
    if depth:
        if "summary" in node:
            result["summary"] = node["summary"]
        result["sections"] = list(node.get("sections", {}))
        if node.get("visibility") == "member":
            if not {"Description", "Notes"}.intersection(result["sections"]):
                result["sections"].append("Notes")
            if "Examples" not in result["sections"]:
                result["sections"].append("Examples")
    owner = node.get("owner")
    keys = node.get("children", [])
    if query:
        needle = query.casefold()
        keys = sorted(
            k
            for k in _descendants(nodes, key)
            if k != key
            and needle
            in " ".join(
                (
                    k,
                    nodes[k]["title"],
                    nodes[k].get("summary", ""),
                    _child(nodes, k, owner or node["title"], depth)["title"],
                )
            ).casefold()
        )
    result["total"] = len(keys)
    result["children"] = [_child(nodes, k, owner, depth) for k in keys[offset:end]]
    if end is not None and end < len(keys):
        result["next_offset"] = end
    return result


def disclose(
    path: str = "",
    *,
    kind: str | None = None,
    system: str | None = None,
    query: str | None = None,
    axes: tuple[str, ...] | list[str] | None = None,
    include_hidden: bool = False,
    level: str | int | None = None,
    section: str | None = None,
    compact: bool | None = None,
    limit: int | None = None,
    offset: int = 0,
    max_chars: int = 4000,
    start: int = 0,
    role: str | None = None,
    listing: bool = False,
    lang: str = "en",
) -> dict[str, Any] | list[str]:
    """List tools by protocol and inspect the installed release without importing scientific code.

    Parameters
    ----------
    path : str
        Leave empty for tools. Open a returned ID, unique short name, qualified
        Python name, guide or example. Use "api" for all public definitions.
    kind : str, optional
        Select calculator, filter, transformer, pipeline, post, query, derived,
        statistic, bin_transform, axis, syntax or view.
    system : str, optional
        Restrict to a host such as binnd, profile, image, field, volume or graph.
    query : str, optional
        Case-insensitive substring of an ID, alias or summary.
    axes : tuple or list of str, optional
        Restrict derived columns by ordered physical axes. No dataset is read.
    include_hidden : bool
        Include columns intended for use through query factories in listings.
    level : int or str, optional
        L0 names, L1 summaries (default), L2 contract, L3 science, L4 examples,
        L5 implementation. Use an integer, L label or lowercase level name.
    section : str, optional
        Read one heading instead of a level, for example Notes.
    compact : bool, optional
        Flat tools default to compact. False adds total, items and next_offset.
        API and registry reference lists default to a detailed index.
    limit : int or None
        Return 1 to 100 rows or all rows with None.
    offset : int
        Zero-based row offset.
    max_chars : int
        Bound a text page to 1 through 16000 characters.
    start : int
        Character offset for content. Follow next_start if present.
    role : str, optional
        Select an API role such as measurement, postprocessor, method or all.
    listing : bool
        List reference definitions under the selected package or class.
    lang : str
        Installed text is English only.

    Returns
    -------
    dict or list
        A fresh ID-to-summary mapping, a list of IDs at L0, a page or a detail.
        The API reference includes records and members outside the tool list.

    Raises
    ------
    KeyError
        Unknown path, section or ambiguous short name.
    ValueError
        Invalid page, selector or incompatible request.

    See Also
    --------
    Bin1D : Inspect a plan's query namespace for geometry-specific columns.
    Post : Inspect operations actually registered in the execution process.

    Notes
    -----
    The snapshot describes built-in providers at build time. Geometry alone
    cannot verify particle fields, frame, units, runtime conditions or stored
    columns. Use a factory for hidden keys. Examples are returned as text.

    Examples
    --------
    >>> from pynbodyext import disclose
    >>> assert "post/profile.bar" in disclose(kind="post", system="profile")
    >>> assert "binnd/derived/A2" in disclose(axes=("rxy",))
    >>> disclose("binnd/derived/A2", level=2)["details"]["particles"]
    ['pos', 'mass']
    >>> assert ">>>" in disclose("post/profile.bar", section="Examples")["content"]
    """
    if lang != "en" or not isinstance(path, str):
        raise ValueError("Use a string path and lang='en'")
    if any(type(v) is not bool for v in (listing, include_hidden)) or compact is not None and type(compact) is not bool:
        raise ValueError("listing, compact and include_hidden must be booleans")
    _validate_pages(limit, offset, start, max_chars)
    depth = _depth(level)
    if query is not None and (not isinstance(query, str) or not query.strip() or depth > 1 or section is not None):
        raise ValueError("Use a nonempty search at L0 or L1")
    if section is not None and (level is not None or not isinstance(section, str)):
        raise ValueError("Read a section separately from a level")
    end = offset + limit if limit is not None else None
    filters = any(x is not None for x in (kind, system, axes))
    if not path and role is None and not listing:
        if depth > 1 or section is not None or start:
            raise ValueError("Select a tool ID before reading details")
        return _flat(kind, system, query, axes, include_hidden, compact is not False, depth, offset, end)
    if filters:
        raise ValueError("Use kind, system and axes on the flat tool list")
    catalog = _catalog()
    nodes = catalog["nodes"]
    path = _api_alias(catalog, path)
    key = _resolve(catalog, path or "api")
    node = nodes[key]
    index = key in ("api", "registry") or key.startswith("registry/") and node["kind"] == "index"
    if listing or role is not None or compact is True or (index and section is None and depth <= 1):
        if depth > 1 or section is not None or start:
            raise ValueError("Select an ID to read a level or section")
        return _list_page(path, key, role, query, bool(compact), depth, offset, end, include_hidden)
    return _read(path, key, depth, section, query, start, max_chars, offset, end)
