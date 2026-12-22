"""Typed query cache and the keys that address it.

Every answer a binned result computes is keyed by *what was asked*: a statistic
pipeline (field, transforms, statistic, weight), a derived or geometry query, or an
applied callable.  The keys are frozen dataclasses so they hash and compare by
value; ``QueryCache`` stores the arrays, and ``invalidate_measure_dependent`` drops
the entries whose meaning depends on an axis measure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .arrays import BinsArray


@dataclass(frozen=True)
class PipelineStatKey:
    field: str
    transforms: tuple[str, ...]
    stat_key: str
    weight_token: Any

    @property
    def name(self) -> str:
        return self.label(self.stat_key)

    def label(self, token: str) -> str:
        """Use a distinct literal label when dot syntax would describe another query."""
        from .statistics import PIPELINE_PARSER

        weight = self.weight_token
        if weight is None or isinstance(weight, str):
            base = ".".join((self.field, *self.transforms, token))
            name = base if weight is None else f"{base}@{weight}"
            if PIPELINE_PARSER.split(name) == (self.field, list(self.transforms), token, weight):
                return name
            marker = "" if weight is None else f", weight={weight!r}"
        else:
            # Anonymous weights cannot claim the name of a real snapshot field.
            kind, value = weight
            marker = f", weight=<{kind}:{value}>"
        return f"stat({self.field!r}, {token!r}, transforms={self.transforms!r}{marker})"


@dataclass(frozen=True)
class DerivedKey:
    scope: str
    name: str


@dataclass(frozen=True)
class ApplyKey:
    query_token: Any
    name: str | None
    empty: float | None  # None represents a NaN fill, since NaN != NaN.
    vectorized: bool


CacheKey = PipelineStatKey | DerivedKey | ApplyKey


def unique_label(label: str, fields: dict[str, Any]) -> str:
    name = label
    i = 1
    while name in fields:
        i += 1
        name = f"{label}#{i}"
    return name


class QueryCache:
    """Typed-key cache for resolved queries."""

    def __init__(self) -> None:
        self._cache: dict[CacheKey, BinsArray] = {}
        self._aliases: dict[tuple[PipelineStatKey, str], BinsArray] = {}
        self._weight_functions: dict[Any, int] = {}

    def weight_function(self, identity: Any) -> tuple[str, int]:
        """Number anonymous functions per grid without serializing process addresses."""
        index = self._weight_functions.setdefault(identity, len(self._weight_functions) + 1)
        return ("callable", index)

    def get(self, key: CacheKey) -> BinsArray | None:
        return self._cache.get(key)

    def statistic(self, key: PipelineStatKey, name: str, mode: str) -> BinsArray | None:
        """Reuse the reduction while retaining each requested spelling on its own view."""
        arr = self.get(key)
        if arr is None or arr.name == name:
            return arr
        alias = (key, name)
        if alias not in self._aliases:
            self._aliases[alias] = type(arr)._from_values(
                arr.bins, arr, name=name, field=arr.field, mode=mode, copy=False, provenance=arr.provenance
            )
        return self._aliases[alias]

    def put(self, key: CacheKey, arr: BinsArray) -> None:
        self._cache[key] = arr

    @property
    def num_cached(self) -> int:
        return len(self._cache)

    def keys(self) -> list[CacheKey]:
        return list(self._cache)

    def names(self) -> set[str]:
        return {name for _, name in self._aliases} | {
            arr.name if isinstance(key, PipelineStatKey) and arr.name else key.name
            for key, arr in self._cache.items()
            if not isinstance(key, ApplyKey)
        }

    def materialized(self) -> dict[str, BinsArray]:
        """Keep named statistics addressable even if an apply used the same label."""
        fields: dict[str, BinsArray] = {}
        for (_, name), arr in self._aliases.items():
            fields[unique_label(name, fields)] = arr
        for key, arr in sorted(self._cache.items(), key=lambda item: isinstance(item[0], ApplyKey)):
            label = key.name if isinstance(key, DerivedKey) else (arr.name or "apply")
            fields[unique_label(label, fields)] = arr
        return fields

    def clear(self) -> None:
        self._aliases.clear()
        self._weight_functions.clear()
        self._cache.clear()

    def invalidate_measure_dependent(self) -> tuple[int, list[str]]:
        """Clear cached entries that depend on the axis measure.

        Legacy callbacks have no dependency lists, so invalidate all derived
        values conservatively. Keep particle-only statistics and apply results.
        """
        keys = [k for k in self._cache if isinstance(k, DerivedKey) and k.scope != "particles"]
        for key in keys:
            del self._cache[key]
        return len(keys), [k.name for k in keys]


def _cache_key_for_stat(field: str, transforms: tuple[str, ...], stat_key: str, weight_token: Any) -> PipelineStatKey:
    return PipelineStatKey(field, transforms, stat_key, weight_token)
