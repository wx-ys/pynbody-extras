"""Attach catalogue metadata to the bin grammar and axis methods that implement it."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

_T = TypeVar("_T")


class QueryForm(NamedTuple):
    owner: object
    source: str | tuple[str, ...]


_FORMS: dict[tuple[str, str], QueryForm] = {}


def query_form(group: str, key: str, source: str | tuple[str, ...] | None = None) -> Callable[[_T], _T]:
    """Describe a registry attribute, syntax string or set of parse examples at its owner."""

    def bind(owner: _T) -> _T:
        form = QueryForm(owner, key if source is None else source)
        if _FORMS.setdefault((group, key), form) != form:
            raise ValueError(f"Duplicate bin query form {group}/{key}")
        return owner

    return bind


def query_forms(group: str) -> dict[str, QueryForm]:
    """Return a detached mapping of the installed forms in a single group."""
    return {key: form for (section, key), form in _FORMS.items() if section == group}
