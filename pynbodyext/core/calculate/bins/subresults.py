"""Cache and spawning of :class:`SubBinNDResult` sub-results."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.family import Family
from pynbody.filt import Filter
from pynbody.snapshot import SimSnap

from pynbodyext.core.calculate.nodes.filters import FilterBase

from ._query_engines import scoped_bin_calculator
from .selectors import is_bool_array

if TYPE_CHECKING:
    from .result import BinNDResult, SubBinNDResult


SELECTOR_TYPES: tuple[type, ...] = (FilterBase, Filter, Family)


def _is_sim_like(value: Any) -> bool:
    return isinstance(value, SimSnap)


class BinSubresultStore:
    def __init__(self, owner: BinNDResult) -> None:
        self._owner = owner
        self._path: tuple[str, ...] = ()
        self._label = ""
        self._cache: dict[tuple[str, ...], SubBinNDResult] = {}

    def values(self):
        return self._cache.values()

    def measured_subsets(self):
        """Expose paths relative to this grid without rereading particle indices."""
        depth = len(self._path)
        for path, sub in self._owner.root._subresults._cache.items():
            if len(path) > depth and path[:depth] == self._path:
                label = sub._subresults._label
                yield label.removeprefix(self._label + "/") if depth else label, sub

    def count(self) -> int:
        root = self._owner.root
        return len(root._subresults._cache)

    def total_cached_arr(self) -> int:
        root = self._owner.root
        total = root.cache.num_cached
        for subresult in root._subresults.values():
            total += subresult.cache.num_cached
        return total

    def get(self, subset: Any, *, token: str | None = None, label: str | None = None) -> SubBinNDResult:
        cache = self._owner.root._subresults._cache
        token = token or self.subset_cache_key(subset)
        path = (*self._path, token)
        if path not in cache:
            sub = self.spawn(subset)
            sub._subresults._path = path
            sub._subresults._label = "/".join(filter(None, (self._label, label or token)))
            cache[path] = sub
        return cache[path]

    def spawn(self, subset: Any) -> SubBinNDResult:
        owner = self._owner
        return owner._calculator._executor().spawn_result(owner.root, subset)

    def subset_cache_key(self, subset: Any) -> str:
        root_sim = self._owner.root.sim
        if subset is root_sim:
            return "__root__"
        if hasattr(subset, "get_index_list"):
            try:
                indices = np.asarray(subset.get_index_list(root_sim), dtype=np.int64)
            except Exception as exc:
                raise TypeError("SimSnap subset cannot be mapped to the root BinNDResult sim.") from exc
            # Hash bytes to keep the dict key O(1) in memory; SHA-1 collision risk is negligible.
            digest = hashlib.sha1(indices.tobytes()).hexdigest()
            return f"indices:{len(indices)}:{digest}"
        raise TypeError("SubBinNDResult requires a SimSnap subset that can be mapped to the root sim.")

    def from_key(self, key: Any) -> SubBinNDResult:
        """Resolve *key* to a SubBinNDResult, choosing a readable cache key where possible."""
        owner = self._owner

        if isinstance(key, FilterBase):
            signature = key.to_signature()
            token = signature.hash
            cached = owner.root._subresults._cache.get((*self._path, token))
            if cached is not None:
                return cached
            context = owner.root._eager_context
            if context is None:
                sub = owner.sim[key]
            else:
                mask = scoped_bin_calculator(key, context)(owner.sim)
                sub = owner.sim[np.where(mask)[0]]
            if not _is_sim_like(sub):
                raise TypeError("FilterBase selector did not produce a SimSnap subset.")
            return self.get(sub, token=token, label=signature.pretty())

        if isinstance(key, Filter):
            sub = owner.sim[key]
            if not _is_sim_like(sub):
                raise TypeError("Filter selector did not produce a SimSnap subset.")
            return self.get(sub)

        if isinstance(key, Family):
            sub = owner.sim[key]
            if not _is_sim_like(sub):
                raise TypeError("Family selector did not produce a SimSnap subset.")
            return self.get(sub, token=key.name)

        # Generic: bool mask, arbitrary sim subscript, …
        if is_bool_array(key):
            mask = np.asarray(key, dtype=bool)
            if len(mask) == len(owner.sim):
                return self.get(owner.sim[mask])
            if len(mask) == owner.nbins:
                raise TypeError("Bin boolean masks must use bins.particles_at_bin[mask].")
            raise ValueError("Boolean selector length must match the current sim length for particle selection.")

        try:
            subset = owner.sim[key]
        except Exception as exc:
            raise TypeError(f"Unsupported BinNDResult selector: {key!r}.") from exc

        if _is_sim_like(subset):
            return self.get(subset)

        raise TypeError(f"Selector did not produce a SimSnap subset: {type(subset)!r}.")
