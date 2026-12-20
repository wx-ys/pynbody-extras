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
        base = ".".join((self.field, *self.transforms, self.stat_key))
        if self.weight_token is None:
            return base
        if isinstance(self.weight_token, str):
            return f"{base}@{self.weight_token}"
        kind, value = self.weight_token
        # Anonymous weights must not claim the unweighted field on disk.
        return f"{base}@<array:{value}>" if kind == "array" else f"{base}@<callable>"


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

    def get(self, key: CacheKey) -> BinsArray | None:
        return self._cache.get(key)

    def put(self, key: CacheKey, arr: BinsArray) -> None:
        self._cache[key] = arr

    @property
    def num_cached(self) -> int:
        return len(self._cache)

    def keys(self) -> list[CacheKey]:
        return list(self._cache)

    def materialized(self) -> dict[str, BinsArray]:
        """Keep named statistics addressable even if an apply used the same label."""
        fields: dict[str, BinsArray] = {}
        for key, arr in sorted(self._cache.items(), key=lambda item: isinstance(item[0], ApplyKey)):
            label = (arr.name or "apply") if isinstance(key, ApplyKey) else key.name
            fields[unique_label(label, fields)] = arr
        return fields

    def clear(self) -> None:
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
