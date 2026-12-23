"""Build checked member access examples. Never evaluate an annotation or invoke a member."""

from __future__ import annotations

import inspect
from importlib import import_module
from typing import Any


def _arguments(raw: Any) -> list[str]:
    """Use the actual descriptor to bind a minimal call, including positional-only slots."""
    signature = inspect.signature(getattr(raw, "__func__", raw))
    params = list(signature.parameters.values())
    if not isinstance(raw, staticmethod):
        params = params[1:]
    bound = signature.replace(parameters=params)
    positional = []
    keywords = {}
    for arg in params:
        if arg.default is not arg.empty:
            continue
        if arg.kind is arg.KEYWORD_ONLY:
            keywords[arg.name] = arg.name
        elif arg.kind in (arg.POSITIONAL_ONLY, arg.POSITIONAL_OR_KEYWORD):
            positional.append(arg.name)
    bound.bind(*positional, **keywords)
    return [*positional, *(f"{k}={k}" for k in keywords)]


def access_example(name: str, raw: Any, record: dict) -> str:
    """Show access on a supplied object, distinguishing properties, methods and class factories."""
    _, owner, member = name.rsplit(".", 2)
    receiver = "receiver"
    kind = "instance"
    if isinstance(raw, (classmethod, staticmethod)):
        receiver, kind = "cls", "class"
    lead = f"Given {receiver}, the {owner} {kind}"
    expression = f"{receiver}.{member}"
    if record["role"] == "property":
        return f"{lead}. Read the attribute without calling it.\n\n>>> value = {expression}"
    args = _arguments(raw)
    names = [a.split("=")[0] for a in args]
    if names:
        lead += ", and prepared inputs " + ", ".join(names)
    joined = ", ".join(args)
    if member == "__getitem__" and len(args) == 1:
        call = f"{receiver}[{joined}]"
    elif member == "__call__":
        call = f"{receiver}({joined})"
    elif member == "__iter__":
        call = f"iter({receiver})"
    elif member == "__enter__":
        return f"{lead}, use the context manager to pair entry and exit.\n\n>>> with receiver as value:\n...     pass"
    else:
        call = f"{expression}({joined})"
    result = "" if record.get("annotations", {}).get("return") == "None" else "value = "
    return f"{lead}. See L2 for options and types.\n\n>>> {result}{call}"


def add_member_examples(nodes: dict) -> None:
    """Store one binding per definition. The reader resolves the requested receiver at lookup."""
    for key, record in nodes.items():
        if record.get("visibility") != "member" or record["sections"].get("Examples"):
            continue
        name = key.removeprefix("api/")
        module, owner, member = name.rsplit(".", 2)
        raw = inspect.getattr_static(getattr(import_module(module), owner), member)
        record["access"] = access_example(name, raw, record)
