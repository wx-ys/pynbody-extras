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
    """Identify the ordered operations and weights of a binned statistic.

    Attributes
    ----------
    field : str
        Source field before transformation.
    transforms : tuple of str
        Ordered operations on particle values.
    stat_key : str
        Reduction identifier.
    weight_token : object
        Absent, a field name or an opaque weight identity for this grid.

    Notes
    -----
    Use the structural key for caching. The human-readable label can use
    literal syntax to avoid an ambiguous dotted field name.

    See Also
    --------
    StatPipeline : Compute statistics for the bin result.

    Examples
    --------
    >>> from pynbodyext.calculate.bins.query import PipelineStatKey
    >>> weighted = PipelineStatKey("temp", (), "mean", "mass")
    >>> assert weighted.name == "temp.mean@mass"
    >>> assert weighted != PipelineStatKey("temp", (), "mean", None)
    """
    field: str
    transforms: tuple[str, ...]
    stat_key: str
    weight_token: Any

    @property
    def name(self) -> str:
        """Build the cache label with the canonical statistic token."""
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
    """Separate a derived column from identically named queries in other scopes.

    Attributes
    ----------
    scope : str
        Namespace used by the query service.
    name : str
        Column identifier inside the scope.

    See Also
    --------
    QueryCache : Keep geometry and measured fields apart.

    Notes
    -----
    Column lookup includes the namespace. A geometry value and a computed quantity can
    share a label without sharing a cached array. Keep the scope when invalidating a
    particular column.

    Examples
    --------
    >>> from pynbodyext.calculate.bins.query import DerivedKey
    >>> edges = DerivedKey("geometry", "volume")
    >>> field = DerivedKey("derived", "volume")
    >>> assert edges.name == field.name and edges != field
    """
    scope: str
    name: str


@dataclass(frozen=True)
class ApplyKey:
    """Identify a callable reduction and its empty-bin policy in one grid cache.

    Attributes
    ----------
    query_token : object
        Hashable identity of the callable request.
    name : str or None
        Optional query label.
    empty : float or None
        Empty-bin value. None canonicalizes NaN so repeated keys compare equal.
    vectorized : bool
        Whether the callable receives batched input.

    See Also
    --------
    QueryCache : Inspect keys for an individual result.

    Notes
    -----
    A callable can reduce the same particles differently in scalar and batched modes.
    Each mode and empty-bin convention occupies its own cache entry, even for the same
    query token. A zero fill therefore stays distinct from missing data.

    Examples
    --------
    Keep an empty cell distinct from a cell with zero measured signal.

    >>> from pynbodyext.calculate.bins.query import ApplyKey
    >>> empty = ApplyKey("dispersion", "spread", None, False)
    >>> zero = ApplyKey("dispersion", "spread", 0., False)
    >>> assert empty != zero and len({empty, zero}) == 2
    """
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
    """Typed-key cache for resolved queries.

    See Also
    --------
    BinQueryService : Resolve fields in the context of a bin model.

    Notes
    -----
    Each binned result owns its cache. Typed keys distinguish raw statistics,
    registered fields and derived columns. Invalidate measure-dependent
    entries when changing the cell measure. Use `clear` after changes that
    affect all underlying statistics.

    Examples
    --------
    Read the result's cache view before and after requesting a column.

    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2., 4., 6.]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> grid = x(sim)
    >>> before = grid.cache.num_cached
    >>> first = grid["mass.sum"]
    >>> assert grid.cache.num_cached > before
    >>> assert grid["mass.sum"] is first
    """

    def __init__(self) -> None:
        self._cache: dict[CacheKey, BinsArray] = {}
        self._aliases: dict[tuple[PipelineStatKey, str], BinsArray] = {}
        self._weight_functions: dict[Any, int] = {}

    def weight_function(self, identity: Any) -> tuple[str, int]:
        """Number anonymous functions per grid without serializing process addresses."""
        index = self._weight_functions.setdefault(identity, len(self._weight_functions) + 1)
        return ("callable", index)

    def get(self, key: CacheKey) -> BinsArray | None:
        """Look up a cached bin array by key or return None on a miss."""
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
        """Store a bin array under its cache key, replacing any previous value."""
        self._cache[key] = arr

    @property
    def num_cached(self) -> int:
        """Count cached arrays without counting additional spellings of their queries."""
        return len(self._cache)

    def keys(self) -> list[CacheKey]:
        """List the cache keys currently associated with bin arrays."""
        return list(self._cache)

    def names(self) -> set[str]:
        """Collect cached field names and query aliases while omitting callable applications."""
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
        """Drop cached arrays, query aliases and the grid's callable weight identities."""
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
