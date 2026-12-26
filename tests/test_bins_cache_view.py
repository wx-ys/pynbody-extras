"""BinNDResult groups cache/query diagnostics under ``.cache``."""

from __future__ import annotations

from calculate_helpers import radial_grid as _bins
from pynbodyext.calculate.bins.result import BinCacheView


def test_cache_view_diagnostics() -> None:
    bins = _bins()
    assert isinstance(bins.cache, BinCacheView)
    assert bins.cache.queries() == []
    assert bins.cache.num_cached == bins.cache.total_cached == 0
    bins["mass.sum"]
    assert [event["key"] for event in bins.cache.queries()] == ["mass.sum"]
    assert bins.cache.num_cached == bins.cache.total_cached == 1
    bins.dm["count"]
    assert bins.cache.num_cached == 1 and bins.cache.total_cached == 2
    assert bins.cache.report() == {"queries": 1, "total_queries": 2, "subresults": 1}
