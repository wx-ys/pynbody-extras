"""Optimized centre projections agree with the full scan on the same build."""

from unittest.mock import patch

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins import SphRender, sph_render
from pynbodyext.calculate.bins._sph import scatter as scatter


def sample(n=6000, *, dense=False):
    rng = np.random.default_rng(131)
    sim = pynbody.new(gas=n)
    sim.properties["boxsize"] = SimArray(16.0, "kpc")
    sim["pos"] = SimArray(rng.uniform(0, 16, (n, 3)), "kpc")
    sim["pos"][:5, 0] = [0, 0.5, 4, 15.875, 16]
    sim["smooth"] = SimArray(rng.uniform(0.01, 0.25, n), "kpc")
    sim["smooth"][:5] = [0.125, 0.25, 0.0625, 0.125, 0.25]
    if dense:
        sim["smooth"][:] = 8.0
    sim["mass"] = SimArray(rng.lognormal(size=n), "Msol")
    sim["heat"] = SimArray(rng.normal(size=n).astype(np.float32), "K")
    sim["w"] = SimArray(rng.normal(size=n), "Msol")
    sim["heat"][::113] = np.nan
    sim["w"][::117] = np.nan
    return sim


def grid(sim):
    return (Bin1D("z", 0, 16, 25) @ Bin1D("x", 0, 16, 128))(sim)


def compare(left, right):
    assert list(left) == list(right)
    for key, result in left.items():
        ref = right[key]
        assert result.units == ref.units and result.name == ref.name
        np.testing.assert_array_equal(result, ref)
        np.testing.assert_array_equal(np.isfinite(result), np.isfinite(ref))


def test_event_selection_matches_every_pair_across_periodic_seams(monkeypatch):
    require_native()
    monkeypatch.setattr(sph_render, "_SLAB_ROWS", 7)
    sim = sample()
    bins = grid(sim)
    keys = ("heat.mean@mass", "heat.sum@w", "count.density", "heat.p50")
    with patch.object(scatter, "native_slab_index", return_value=None):
        with patch.object(sph_render, "pairs_for_slab", wraps=sph_render.pairs_for_slab) as full:
            reference = SphRender(bins).query(*keys)
    actual_pairs = []

    def capture(*args):
        result = scatter.pairs_for_slab(*args)
        actual_pairs.append((len(args[0]), result))
        return result

    monkeypatch.setattr(sph_render, "pairs_for_slab", capture)
    actual = SphRender(bins).query(*keys)
    compare(actual, reference)
    assert len(actual_pairs) == len(full.call_args_list) > 8
    for (count, result), call in zip(actual_pairs, full.call_args_list, strict=True):
        assert count < len(call.args[0]) // 2
        for left, right in zip(result, scatter.pairs_for_slab(*call.args), strict=True):
            np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("mode", ["small", "dense", "no_native", "overflow", "no_space"])
def test_scan_fallback_keeps_full_slab_inputs(monkeypatch, mode):
    require_native()
    monkeypatch.setattr(sph_render, "_SLAB_ROWS", 8)
    sim = sample(16 if mode == "small" else 4200, dense=mode == "dense")
    bins = grid(sim)
    if mode == "no_native":
        monkeypatch.setattr(scatter, "native_pair_builder", lambda: None)
    if mode == "dense":
        # Avoid materializing a dense full map in this dispatch check.
        sim["smooth"][:] = 6.0
    factory = scatter.native_slab_index()
    assert factory is not None
    called = []

    def index(*args):
        called.append(True)
        if mode == "overflow":
            raise OverflowError
        if mode == "no_space":
            raise MemoryError
        return factory(*args)

    monkeypatch.setattr(scatter, "native_slab_index", lambda: index)
    plan = SphRender(bins, wrap=False)._layout()
    slabs = list(SphRender._slabs(plan["position"][:, ::2], 2 * plan["smooth"], sph_render.slab_grid(plan)))
    assert len(slabs) >= 8
    assert all(selection == slice(None) for _, _, selection in slabs)
    assert bool(called) == (mode in ("overflow", "no_space"))


@pytest.mark.parametrize("keys", [("count",), ("heat.sum@w",), ("mass.density", "heat.sum@w", "count.density")])
@pytest.mark.parametrize("max_rows", [1, 32])
def test_fused_maps_have_identical_scientific_results_and_names(keys, max_rows, monkeypatch):
    require_native()
    monkeypatch.setattr(sph_render, "_SLAB_ROWS", max_rows)
    bins = grid(sample())
    with (
        patch.object(scatter, "native_sum_builder", return_value=None),
        patch.object(scatter, "native_slab_index", return_value=None),
    ):
        reference = SphRender(bins).query(*keys)
    with patch.object(sph_render, "pairs_for_slab", side_effect=AssertionError("unexpected pair fallback")):
        for _ in range(2):
            actual = SphRender(bins).query(*keys)
            compare(actual, reference)
            for name, field in actual.items():
                np.testing.assert_array_equal(field.image.extent, reference[name].image.extent)
                np.testing.assert_array_equal(
                    np.asarray(field).view(np.uint64), np.asarray(reference[name]).view(np.uint64)
                )


@pytest.mark.parametrize("case", ["mixed", "extreme", "missing", "volume", "small", "strict"])
def test_out_of_scope_queries_use_general_path(case, monkeypatch):
    require_native()
    sim = sample(12 if case == "small" else 4500)
    if case == "extreme":
        sim["w"][7] = 2.0**600
    if case == "missing":
        monkeypatch.setattr(scatter, "native_pair_builder", lambda: None)
    bins = grid(sim)
    if case == "volume":
        bins = (Bin1D("x", 0, 16, 20) @ Bin1D("z", 0, 16, 20) @ Bin1D("y", 0, 16, 20))(sim)
    keys = ("heat.sum@w", "heat.mean@mass") if case == "mixed" else ("heat.sum@w", "count")
    with patch.object(sph_render, "pairs_for_slab", wraps=sph_render.pairs_for_slab) as pairs:
        with np.errstate(over="raise" if case == "strict" else "warn"):
            assert list(SphRender(bins).query(*keys)) == list(keys)
        assert pairs.called


def test_large_sum_products_keep_numpy_overflow_warnings():
    require_native()
    sim = sample()
    sim["pos"][1] = [0.0625, 0.5, 0.32]
    sim["smooth"][1] = 0.1
    sim["w"][1] = 100.0
    sim["mass"][1] = np.finfo(float).max
    with np.errstate(over="warn"), pytest.warns(RuntimeWarning, match="overflow"):
        result = grid(sim).sph_render["mass.sum@w"]
    assert np.isposinf(result).any()
