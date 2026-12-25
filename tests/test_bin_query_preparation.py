"""Shared dependencies and particle columns are prepared once per request."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, BinNDResult, derived, statistic
from pynbodyext.calculate.bins.extensions import decode_key, encode_key
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY


@pytest.fixture
def grid(monkeypatch):
    registry = DEFAULT_REGISTRY
    registry.derived_keys()  # Snapshot only after the shipped declarations are committed.
    monkeypatch.setitem(registry.derived._specs, BinNDResult, registry.derived._specs[BinNDResult].copy())
    monkeypatch.setattr(registry.stat, "_classes", registry.stat._classes.copy())
    sim = pynbody.new(star=16)
    sim["pos"] = SimArray(np.column_stack((np.arange(16) + 0.5, np.zeros((16, 2)))), "kpc")
    sim["mass"] = SimArray(np.arange(16) + 1.0, "Msol")
    sim["smooth"] = SimArray(np.ones(16), "kpc")
    return (Bin1D("x", 0, 16, 16) @ Bin1D("y", -0.5, 0.5, 1))(sim)


@pytest.mark.parametrize("smooth", [False, True])
def test_shared_recipe_and_typed_cache_hit(grid, monkeypatch, smooth):
    def layer(name, deps):
        @derived(name, version=2, requires=deps, allow_sph=True)
        def total(model, *, factor=1):
            return factor * sum(model[key] for key in deps)

        return total

    deps = ("mass.sum",)
    for depth in range(10):
        left, right = (layer(f"shared_{side}_{depth}", deps) for side in ("left", "right"))
        deps = (left().name, right().name)
    request = layer("shared_total", deps)(factor=2)
    view = grid.sph_render if smooth else grid
    visits = Counter()
    definition = DEFAULT_REGISTRY.definition

    def record(name):
        visits[name] += 1
        return definition(name)

    monkeypatch.setattr(DEFAULT_REGISTRY, "definition", record)
    recipe = encode_key(request)
    assert max(visits.values()) == 1
    assert decode_key(recipe) == request
    visits.clear()
    result = view[request]
    np.testing.assert_allclose(result.in_units("Msol"), 2048 * view["mass.sum"])
    assert result.provenance["bin_query"] == recipe
    assert sum(visits.values()) <= 2 * len(visits)
    visits.clear()
    assert view[request] is result
    assert not (visits.keys() - {request.name})
    with pytest.raises(ValueError, match="version"):
        view[replace(request, version=3)]
    with pytest.raises(ValueError, match="settings"):
        view[replace(request, params=(("factor", 2), ("factor", 2)))]


def test_overridden_dependency_rebinds_both_grids(grid):
    @BinNDResult.derived("probe_source", allow_sph=True)
    def source(model):
        return 2 * model["count"]

    @derived(version=1, requires=("probe_source",), allow_sph=True)
    def probe_outer(model):
        return model["probe_source"] + 1

    request = probe_outer()
    previous = encode_key(request)
    views = (grid, grid.sph_render)
    for view in views:
        np.testing.assert_allclose(view[request], 2 * view["count"] + 1)

    @BinNDResult.derived("probe_source", overwrite=True, allow_sph=True)
    def replacement(model):
        return 3 * model["count"]

    with pytest.raises(ValueError, match="changed"):
        decode_key(previous)
    for view in views:
        np.testing.assert_allclose(view[request], 3 * view["count"] + 1)
        assert view[request].provenance["bin_query"] == encode_key(request)


@pytest.mark.parametrize("smooth", [False, True])
def test_registration_during_a_callback_cannot_publish_a_stale_column(grid, smooth):
    view = grid.sph_render if smooth else grid

    @BinNDResult.derived("probe_rebinding", allow_sph=True)
    def original(model):
        @BinNDResult.derived("probe_rebinding", overwrite=True, allow_sph=True)
        def replacement(model):
            return 3 * model["count"]

        return 2 * model["count"]

    @derived(version=1, requires=("probe_rebinding",), allow_sph=True)
    def probe_parent(model):
        return model["probe_rebinding"] + 1

    request = probe_parent()
    np.testing.assert_allclose(view[request], 2 * view["count"] + 1)
    np.testing.assert_allclose(view[request], 3 * view["count"] + 1)
    assert view[request].provenance["bin_query"] == encode_key(request)


@pytest.mark.parametrize("batch", [False, True])
def test_registered_statistic_prepared_once(grid, monkeypatch, batch):
    def scatter(data, bins, weights, nbins):
        return np.bincount(bins, weights=data, minlength=nbins)

    @statistic(version=1, batch=scatter if batch else None)
    def probe_total(values):
        return values.sum()

    registry = DEFAULT_REGISTRY
    parse = registry.pipeline.parse
    stat = registry.stat.get("probe_total")
    validate = type(stat).validate_weight
    tokens, validations = [], []

    def record(key):
        tokens.append(key)
        return parse(key)

    def check(self, weighted):
        validations.append(weighted)
        return validate(self, weighted)

    monkeypatch.setattr(registry.pipeline, "parse", record)
    monkeypatch.setattr(type(stat), "validate_weight", check)
    label = "mass.probe_total"
    result = grid.query(label, "mass.mean", "count", "mass.p12.5", method="inverted_cdf")
    np.testing.assert_array_equal(result[label].in_units("Msol"), result["mass.mean"])
    assert result["mass.p12.5"].name == "mass.icdf12.5"
    assert tokens == [label, "mass.mean", "count", "mass.p12.5"]
    assert validations == [False]
    assert result[label] is grid[label]
    with pytest.raises(ValueError, match="weight"):
        grid.query(label + "@mass")
    with pytest.raises(ValueError, match="weight"):
        stat(np.ones(2), np.ones(2))
    if batch:
        with pytest.raises(ValueError, match="weight"):
            stat.vectorized_call(np.ones(2), np.arange(2), np.ones(2), 2)


@pytest.mark.parametrize("smooth", [False, True])
def test_reject_unsupported_weight_before_evaluating_any_query(grid, monkeypatch, smooth):
    view = grid.sph_render if smooth else grid
    minimum = type(DEFAULT_REGISTRY.stat.get("min"))
    validate = minimum.validate_weight
    checks = []

    def check(self, weighted):
        checks.append(weighted)
        return validate(self, weighted)

    def unexpected(*args, **kwargs):
        pytest.fail("evaluated count before validating the batch")

    monkeypatch.setattr(minimum, "validate_weight", check)
    with monkeypatch.context() as guard:
        if smooth:
            guard.setattr(type(view), "_batch", unexpected)
        else:
            guard.setattr(type(grid._query_service), "_resolve", unexpected)
        with pytest.raises(ValueError, match="weight"):
            view.query("count", "mass.min@missing")
    assert checks == [True]
    assert grid.cache.num_cached == 0
    if smooth:
        assert "count" not in view._renders
    with pytest.raises(ValueError, match="weight"):
        view["mass.min@missing"]
    with pytest.raises(ValueError, match="weight"):
        view.stat("mass", "min", weight="missing")
    assert checks == [True, True, True]


@pytest.mark.parametrize("grouped", [False, True])
def test_stat_pipeline_validates_direct_calls(grid, grouped):
    from pynbodyext.calculate.bins.query import QueryCache, StatPipeline

    engine = StatPipeline(grid.model, grid, QueryCache())
    minimum = DEFAULT_REGISTRY.stat.get("min")
    with pytest.raises(ValueError, match="weight"):
        if grouped:
            engine.compute_many("x", [], [minimum], weight="mass", query_keys=["x.min@mass"])
        else:
            engine.compute("x", [], minimum, weight="mass")


def test_weighted_statistic_checked_once_for_each_support(grid, monkeypatch):
    def scatter(data, bins, weights, nbins):
        return np.bincount(bins, weights=data * weights, minlength=nbins)

    @statistic(version=1, sph=scatter)
    def probe_shared_weight_support(values, *, weights):
        return np.dot(values, weights)

    stat = DEFAULT_REGISTRY.stat.get("probe_shared_weight_support")
    validations = []
    monkeypatch.setattr(type(stat), "validate_weight", lambda self, weighted: validations.append(weighted))
    key = "mass.probe_shared_weight_support@mass"
    for view in (grid, grid.sph_render):
        result = view.query(key)[key]
        np.testing.assert_allclose(result, view["mass.sum@mass"])
    assert validations == [True, True]


def test_custom_parser_controls_direct_and_grouped_statistics(grid, monkeypatch):
    from pynbodyext.calculate.bins.extensions import BinExtensionRegistry

    calls = []

    class Registry(BinExtensionRegistry):
        @staticmethod
        def parse_pipeline_key(key):
            calls.append(key)
            return BinExtensionRegistry.parse_pipeline_key("mass.sum" if key == "x.mean" else key)

    monkeypatch.setattr(grid._query_service, "_extensions", Registry(DEFAULT_REGISTRY.derived))
    batch = grid.query("x.mean", "count")
    assert calls == ["x.mean", "count"]
    assert batch["x.mean"] is grid["x.mean"]
    np.testing.assert_allclose(batch["x.mean"].in_units("Msol"), grid["mass.sum"])
