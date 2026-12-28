"""Grid previews use metadata and leave measurements and geometry alone."""

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, BinAxis, SavedBins


def test_saved_grid_and_live_axis_show_compact_metadata(monkeypatch):
    sim = pynbody.new(star=2)
    sim["pos"] = SimArray([[0.2, 0, 0], [1.2, 0, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 2.0], "Msol")
    live = Bin1D("r", edges=np.linspace(0, 4, 201), alias="radius")(sim)
    saved = live.select("mass.sum", "count")

    def unexpected(*args):
        raise AssertionError("preview accessed a measurement or built an array")

    monkeypatch.setattr(SavedBins, "__getitem__", unexpected)
    for attribute in ("measure", "edges", "is_continuous"):
        monkeypatch.setattr(BinAxis, attribute, property(unexpected))
    summary = repr(saved)
    assert "SavedBins" in summary and "object at" not in summary
    assert "shape=(200,)" in summary and "radius" in summary
    assert "count" in summary and "mass.sum" in summary
    axis = repr(live.axes.radius)
    assert axis == repr(saved.axes.radius)
    assert "nbins=200" in axis and "kpc" in axis and "prop='r'" in axis
    assert len(axis) < 150 and "\n" not in axis


def test_axis_reports_outer_endpoints_even_for_gaps_and_large_integers():
    base = 2**53 + 1
    bounds = np.arange(base, base + 4, dtype=np.uint64)
    axis = BinAxis("id", lambda sim: None, bounds[::2], bounds[1::2], include_rightmost=False)
    text = repr(axis)
    assert f"first_low={base}" in text and f"last_high={base + 3}" in text
    assert "include_rightmost=False" in text and "0x" not in text


def test_saved_grid_limits_the_field_list():
    sim = pynbody.new(star=1)
    live = Bin1D("x", edges=[-1, 1])(sim)
    labels = {f"count_{i:03}": "count" for i in reversed(range(20))}
    text = repr(live.select(**labels))
    assert "count_000" in text and "count_019" not in text
    assert "+17" in text and len(text) < 150
