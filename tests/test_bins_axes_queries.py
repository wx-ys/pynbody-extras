"""BinNDResult exposes axes as one accessor and queries as one catalog."""

from __future__ import annotations

from calculate_helpers import radial_grid as _bins

from pynbodyext.calculate.bins.axes import BinAxisAccessor
from pynbodyext.calculate.bins.result import BinQueriesView


def test_axes_is_a_single_accessor() -> None:
    bins = _bins()
    assert isinstance(bins.axes, BinAxisAccessor)
    assert len(bins.axes) == 1
    assert [ax.alias for ax in bins.axes] == ["r"]
    assert bins.axes.r is bins.axes["r"] is bins.axes[0]
    assert bins.axes.find({"r"}).alias == "r"


def test_queries_view_catalog_and_explicit() -> None:
    bins = _bins()
    assert isinstance(bins.queries, BinQueriesView)
    assert "count" in bins.queries.names()
    assert isinstance(bins.queries.properties(), list)
    assert list(bins.queries.explicit("mass", "sum").grid) == [2.0, 2.0, 2.0]
