"""Slab geometry is shared across scalar fields without sharing valid support."""

from unittest.mock import patch

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins import SphRender, sph_render
from pynbodyext.calculate.bins._sph import scatter as _sph_scatter


def _source():
    sim = pynbody.new(gas=5)
    sim["pos"] = SimArray([[0.8, 0.5, 0.5], [1.0, 0.5, 0.5], [2.7, 0.5, 0.5], [2.5, 1.1, 0.4], [3.95, 0.5, 0.5]], "kpc")
    sim["smooth"] = SimArray(np.full(5, 450.0), "pc")
    sim["mass"] = SimArray([1.0, 3.0, 4.0, 0.0, 2.0], "Msol")
    sim["temperature"] = SimArray(np.array([10, np.nan, 30, 90, 50], dtype=np.float32), "K")
    sim["speed"] = SimArray(np.array([np.nan, -3.0, 7.0, -6.0, 4.0], dtype=np.float32), "km s^-1")
    sim["weight"] = SimArray([1e308, 1e308, 1e-300, 1e-300, np.nan], "Msol")
    sim["signed"] = SimArray([1.0, -1.0, -3.0, 1.0, 0.0], "Msol")
    sim.properties["boxsize"] = SimArray(4.0, "kpc")
    return sim


def _view(sim, volume=False):
    axes = Bin1D("y", 0, 2, 4) @ Bin1D("x", 0, 4, 8)
    if volume:
        axes = axes @ Bin1D("z", 0, 1, 2)
    return axes(sim)


@pytest.mark.parametrize("volume", [False, True])
@pytest.mark.parametrize("numpy_only", [False, True])
def test_one_geometry_per_slab_despite_different_fields_masks_and_units(monkeypatch, volume, numpy_only):
    if numpy_only:
        monkeypatch.setattr(_sph_scatter, "native_pair_builder", lambda: None)
    monkeypatch.setattr(sph_render, "_SLAB_ROWS", 2)
    sim = _source()
    initial = np.array(sim["pos"])
    bins = _view(sim, volume)
    keys = (
        "temperature.mean@mass",
        "temperature.icdf50@weight",
        "speed.abs.disp@mass",
        "speed.mean@weight",
        "speed.sum@signed",
        "mass.density",
        "count.density",
        "speed.min",
    )
    expected = {key: SphRender(bins)[key] for key in keys}
    view = bins.sph_render
    with patch.object(sph_render, "pairs_for_slab", wraps=sph_render.pairs_for_slab) as scatter:
        result = view.query(*keys)
        assert list(result) == list(keys)
        assert scatter.call_count == 4
        assert [call.args[6:8] for call in scatter.call_args_list] == [(0, 2), (2, 4), (4, 6), (6, 8)]
        for key, value in result.items():
            np.testing.assert_array_equal(value, expected[key])
            assert value.units == expected[key].units
            assert value.name == expected[key].name
            assert view[key] is value
        assert result["temperature.mean@mass"].units == Unit("K")
        assert result["speed.sum@signed"].units == Unit("Msol km s^-1")
        assert scatter.call_count == 4
    np.testing.assert_array_equal(sim["pos"], initial)


def test_independent_valid_pairs_and_denominators_in_shared_native_precision():
    sim = _source()
    sim["pos"][:] = 1.0
    sim["mass"] = SimArray(np.array([1, 3, 4, 0, 2], dtype=np.float32), "Msol")
    view = _view(sim).sph_render
    a, b, c = view.query("temperature.mean@mass", "speed.mean@mass", "speed.p50@mass").values()
    assert a[1, 1] == pytest.approx((10 + 120 + 100) / 7)
    assert b[1, 1] == pytest.approx((-9 + 28 + 8) / 9)
    assert np.isfinite(c[1, 1])
    assert np.isnan(a[0, -1]) and np.isnan(b[0, -1])


def test_empty_view_and_rejection_before_shared_geometry():
    sim = _source()
    sim["pos"][:] = 50.0
    view = _view(sim).sph_render(wrap=False)
    with patch.object(sph_render, "pairs_for_slab", wraps=sph_render.pairs_for_slab) as scatter:
        with pytest.raises(ValueError, match="nonnegative"):
            view.query("temperature.mean@mass", "speed.sum@signed", "speed.disp@signed")
        a, b = view.query("temperature.mean@mass", "speed.sum@signed").values()
        assert not scatter.called
        assert np.isnan(a).all() and (b == 0).all()
