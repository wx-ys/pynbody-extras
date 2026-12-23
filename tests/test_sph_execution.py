"""Upstream projections retain per-pixel arithmetic across scheduling choices."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, get_ident
from unittest.mock import patch

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins import SphRender


def source(n=97):
    rng = np.random.default_rng(24)
    sim = pynbody.new(gas=n)
    sim["pos"] = SimArray(rng.uniform(-2, 2, (n, 3)), "kpc")
    sim.properties["boxsize"] = SimArray(4.0, "kpc")
    sim["smooth"] = SimArray(rng.uniform(120, 720, n), "pc")
    sim["mass"] = SimArray(rng.lognormal(size=n), "Msol")
    sim["heat"] = SimArray(rng.normal(size=n).astype(np.float32), "K")
    sim["flux"] = SimArray(rng.lognormal(size=n), "km s^-1")
    return sim


def bins(sim, volume=False):
    grid = Bin1D("y", -2, 2, 12) @ Bin1D("x", -2, 2, 16)
    if volume:
        grid = grid @ Bin1D("z", -2, 2, 6)
    return grid(sim)


@pytest.mark.parametrize("volume", [True, False])
@pytest.mark.parametrize("workers", [1, 2, None, 4])
def test_shared_totals_are_exact_and_do_not_change_axis_order(volume, workers):
    result = bins(source(), volume)
    keys = ("mass.density", "heat.mean@mass", "flux.mean@mass", "flux.rms@mass")
    reference = {k: SphRender(result, sampling="pynbody")[k] for k in keys}
    view = result.sph_render(sampling="pynbody", workers=workers)
    assert view is view(workers=workers)
    with patch.object(view, "_render_cells", wraps=view._render_cells) as render:
        actual = view.query(*keys)
        assert list(actual) == list(keys)
        assert render.call_count == 5
        for k, expected in reference.items():
            np.testing.assert_array_equal(actual[k], expected)
            assert actual[k].units == expected.units
            assert view[k] is actual[k]
        assert render.call_count == 5


@pytest.mark.parametrize("same,expected", [(True, 3), (False, 4)])
def test_support_depends_on_transformed_values_and_mask(same, expected):
    sim = source()
    sim["heat"][0] = np.nan
    sim["flux"][0 if same else 1] = np.inf
    sim["mass"][3] = np.nan
    sim["mass"][4] = 0
    sim["mass"][5] = 1e300
    result = bins(sim)
    keys = ("heat.abs.mean@mass", "flux.rms@mass")
    view = result.sph_render(sampling="pynbody", workers=2)
    with patch.object(view, "_render_cells", wraps=view._render_cells) as render:
        actual = view.query(*keys)
        assert render.call_count == expected
    for k in keys:
        np.testing.assert_array_equal(actual[k], SphRender(result, sampling="pynbody")[k])


def test_different_weight_sources_are_independent():
    sim = source()
    sim["other"] = sim["mass"].copy()
    sim["other"][0] *= 3
    view = bins(sim).sph_render(sampling="pynbody", workers=2)
    with patch.object(view, "_render_cells", wraps=view._render_cells) as render:
        data = view.query("flux.mean@mass", "flux.mean@other")
        assert render.call_count == 4
    assert not np.array_equal(*data.values(), equal_nan=True)


@pytest.mark.parametrize("weighted", [True, False])
def test_projection_inputs_retain_original_transform_precision(weighted, monkeypatch):
    from pynbodyext.calculate.bins import statistics

    monkeypatch.setitem(statistics._PIPELINE_TRANSFORMS, "single", lambda v: v.astype(np.float32))
    sim = source()
    sim["heat"][0] = np.nan
    sim["mass"][1] = 1e-90
    view = bins(sim).sph_render(sampling="pynbody", workers=1)
    values = np.asarray(sim["heat"], dtype=np.float32)
    weights = np.asarray(sim["mass"], dtype=float) if weighted else np.ones_like(values)
    valid = np.isfinite(values) & np.isfinite(weights)
    weights = np.where(valid, weights, 0.0)
    values = np.where(valid, values, 0.0)
    weights = np.ldexp(weights, -np.frexp(np.max(np.abs(weights)))[1])
    values = np.ldexp(values, -np.frexp(np.max(np.abs(values)))[1])
    suffix = "@mass" if weighted else ""
    with patch.object(view, "_render_cells", wraps=view._render_cells) as render:
        view.query("heat.single.mean" + suffix, "heat.single.rms" + suffix)
    expected = (weights, values * weights, values * values * weights)
    for call, array in zip(render.call_args_list, expected, strict=True):
        assert call.args[0].dtype == array.dtype
        np.testing.assert_array_equal(call.args[0], array)


@pytest.mark.parametrize("workers", [1, 2])
def test_worker_respects_callers_numpy_error_policy(workers):
    sim = source()
    sim["flux"][:2] = [1e-300, 1e300]
    view = bins(sim).sph_render(sampling="pynbody", workers=workers)
    with np.errstate(under="raise"), pytest.raises(FloatingPointError):
        view.query("flux.mean", "heat.mean")
    assert not view._renders


def test_parallel_execution_and_atomic_failure(monkeypatch):
    result = bins(source())
    view = result.sph_render(sampling="pynbody", workers=2)
    original = view._render_cells
    threads = set()
    gate = Barrier(2, timeout=10)

    def wait_for_peer(q):
        threads.add(get_ident())
        gate.wait()
        return original(q)

    def broken(q):
        raise RuntimeError("interrupted render")

    monkeypatch.setattr(view, "_render_cells", broken)
    with pytest.raises(RuntimeError, match="interrupted"):
        view.query("flux.sum", "heat.sum")
    assert not view._renders
    monkeypatch.setattr(view, "_render_cells", wait_for_peer)
    out = view.query("flux.sum", "heat.sum")
    assert len(threads) == 2
    for name, field in out.items():
        np.testing.assert_array_equal(field, SphRender(result, sampling="pynbody")[name])


@pytest.mark.parametrize("workers", [0, -1, 1.2, True, "all"])
def test_invalid_worker_settings(workers):
    with pytest.raises(ValueError, match="workers"):
        bins(source()).sph_render(workers=workers)


def test_serial_request_never_submits_work(monkeypatch):
    def fail(*a, **kw):
        pytest.fail("unexpected thread pool")

    view = bins(source()).sph_render(sampling="pynbody", workers=1)
    monkeypatch.setattr(ThreadPoolExecutor, "submit", fail)
    assert len(view.query("flux.mean", "heat.mean")) == 2


def test_serial_projections_release_completed_volume_scratch(monkeypatch):
    from weakref import ref

    view = bins(source(), volume=True).sph_render(sampling="pynbody", workers=1)
    render = view._render_cells
    buffers = []

    def track(q):
        if len(buffers) == 2:
            assert buffers[1]() is None
        result = render(q)
        buffers.append(ref(result))
        return result

    monkeypatch.setattr(view, "_render_cells", track)
    view.query("flux.mean", "heat.mean@mass")
    assert len(buffers) == 4


@pytest.mark.parametrize("sampling", ["center", "pynbody"])
def test_prepared_and_cache_grid_integration(tmp_path, sampling):
    from pynbodyext.calculate.bins import prepare_sph

    sim = source()
    prepared = prepare_sph(sim)
    result = bins(sim)
    reference = result.sph_render(sampling=sampling)["mass.density"]
    view = result.sph_render(sampling=sampling, prepared=prepared)
    assert view is view(prepared=prepared)
    np.testing.assert_array_equal(view["mass.density"], reference)
    np.testing.assert_array_equal(result.sph_render(cache=tmp_path, sampling=sampling)["mass.density"], reference)
    with pytest.raises(ValueError):
        result.sph_render(prepared=prepared, cache=tmp_path)
    with pytest.raises(ValueError):
        result.sph_render(prepared=prepared, smooth="kdtree")["mass.density"]
    sim["pos"][0, 0] += 0.1
    with pytest.raises(ValueError):
        bins(sim).sph_render(prepared=prepared)["mass.density"]
