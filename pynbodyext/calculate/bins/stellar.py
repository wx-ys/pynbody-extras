"""Compatibility imports for stellar queries and profile operations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._groups import query_aliases

from .profiles import AbundanceGradientResult as AbundanceGradientResult

if TYPE_CHECKING:
    from pynbodyext.extensions.bin_derived.stellar import (
        AbundanceQueries as AbundanceQueries,
        SpinQueries as SpinQueries,
        abundance as abundance,
        register as register,
        spin as spin,
    )
    from pynbodyext.extensions.profile_posts.stellar import (
        AbundanceGradient as AbundanceGradient,
        SpinAngle as SpinAngle,
    )

_query, _query_names = query_aliases(globals(), "stellar", ("SpinQueries", "AbundanceQueries", "spin", "abundance"))

_POSTS = {"SpinAngle": "profile.spin_angle", "AbundanceGradient": "profile.abundance_gradient"}


def __getattr__(name: str) -> Any:
    if name in _POSTS:
        from pynbodyext._assembly import resolve_post

        return resolve_post(_POSTS[name])
    return _query(name)


def __dir__() -> list[str]:
    return sorted(set(_query_names()) | _POSTS.keys())
