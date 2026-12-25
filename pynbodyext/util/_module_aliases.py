"""Shared helpers for checked lazy exports and declaration identity."""

from importlib import import_module
from typing import Any


def same_declaration(previous: type, current: type) -> bool:
    """Recognize the same class rebuilt by reloading its declaring module."""
    return (previous.__module__, previous.__qualname__) == (current.__module__, current.__qualname__)


def lazy_export(namespace: dict[str, Any], routes: dict[str, str], name: str) -> Any:
    """Import exactly the owner named by a checked, package-local export table."""
    path = routes.get(name)
    if path is None:
        raise AttributeError(f"module {namespace['__name__']!r} has no attribute {name!r}")
    module = import_module(path)
    value = module if module.__name__.rsplit(".", 1)[-1] == name and name not in vars(module) else getattr(module, name)
    namespace[name] = value
    return value
