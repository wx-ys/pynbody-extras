"""Bin extensions share discovery, evaluation, identity and invalidation."""

import pickle

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, BinNDResult, calculator_from_signature
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY, BinsRegistry
from pynbodyext.calculate.bins.statistics import Mean


def particles():
    sim = pynbody.new(star=3)
    sim["pos"] = SimArray([[0.2, 0, 0], [0.5, 0, 0], [1.5, 0, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 3.0, 5.0], "Msol")
    sim["smooth"] = SimArray([0.3, 0.3, 0.3], "kpc")
    return sim


def test_grid_uses_one_model_and_retains_direct_query_methods():
    grid = Bin1D("x", edges=[0, 1, 2])(particles())
    child = grid[grid.sim["mass"] > 2]
    assert child.parent is child.root is grid
    assert child.model.owner is child and child.model.parent is grid.model
    np.testing.assert_array_equal(child.particles_at_bin[0]["mass"], [3.0])
    assert not set(vars(child)).intersection(
        {"_axes", "_bin_data", "_bin_indptr", "_particle_bin", "_valid_mask", "_calculator", "_scope_signature"}
    )
    service = child._query_service
    direct = service.compute_query("count")
    np.testing.assert_array_equal(direct, child["count"])
    np.testing.assert_array_equal(service.wrap([1, 1], name="example"), direct)
    assert service.weight_cache_token("mass") == "mass"
    assert service.callable_cache_token(len) != service.callable_cache_token(sum)


def test_manual_callbacks_use_the_standard_registry_only():
    assert "derived_property" not in vars(BinNDResult)
    assert not hasattr(BinNDResult._extensions, "_derived_specs")


def test_default_registry_matches_dispatch_and_isolated_registry_does_not_leak():
    @Bin1D.derived("double_count_probe")
    def double_count(b):
        return 2 * b["count"]

    private = BinsRegistry()
    private.register_derived("isolated")(double_count)
    assert "double_count_probe" in DEFAULT_REGISTRY.derived_keys()
    assert "isolated" not in DEFAULT_REGISTRY.derived_keys()
    assert private.derived_keys() == ["isolated"]
    grid = Bin1D("rxy", edges=[0, 1, 2])(particles())
    np.testing.assert_array_equal(grid["double_count_probe"], [4, 2])


@pytest.fixture
def extension_registry(monkeypatch):
    registry = DEFAULT_REGISTRY
    registry.derived_keys()  # Snapshot only after the shipped declarations are committed.
    monkeypatch.setitem(registry.derived._specs, BinNDResult, registry.derived._specs[BinNDResult].copy())
    monkeypatch.setattr(registry.stat, "_classes", registry.stat._classes.copy())
    monkeypatch.setattr(registry.pipeline, "_transforms", registry.pipeline._transforms.copy())
    monkeypatch.setattr(registry.pipeline, "versions", registry.pipeline.versions.copy())
    return registry


@pytest.mark.parametrize("key", ["mass.mean", "mass.abs.p12.5@mass", "mass.MED", "density", "count.sum.density"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_manual_registration_cannot_claim_a_query(extension_registry, key, overwrite):
    axis = Bin1D("rxy", edges=[0, 1, 2])
    plan = axis.with_active([key])
    grid = plan(particles())
    column = grid[key]
    description = axis.queries.describe(key)
    with pytest.raises(ValueError) as error:
        Bin1D.derived(key, overwrite=overwrite)(lambda g: g["count"])
    assert key in str(error.value)
    assert grid[key] is column
    assert grid.queries.describe(key) == description
    assert axis.with_active([key]).signature_key == plan.signature_key
    rebuilt = calculator_from_signature(plan.to_signature().to_json())
    np.testing.assert_array_equal(rebuilt(particles())[key], column)


def test_density_cannot_be_rebound_to_another_builtin(extension_registry):
    original = extension_registry.definition("density")
    with pytest.raises(ValueError, match="density"):
        BinNDResult.derived("density", overwrite=True)(extension_registry.definition("count").func)
    assert extension_registry.definition("density") is original


def test_subclass_cannot_publish_a_different_builtin_as_density(extension_registry):
    class Sub(BinNDResult):
        pass

    with pytest.raises(ValueError, match="density"):
        Sub.derived("density")(extension_registry.definition("count").func)
    assert Sub not in extension_registry.derived._specs


def test_restored_local_registry_only_accepts_identifiers():
    from pynbodyext.calculate.bins.statistics import StatRegistry

    registry = BinsRegistry(stat=StatRegistry([Mean]))
    registry.register_derived("local_column", version=0)(np.abs)
    restored = pickle.loads(pickle.dumps(registry))
    assert restored.derived_keys() == ["local_column"]
    with pytest.raises(ValueError, match="mass.probe.mean"):
        restored.register_derived("mass.probe.mean")(np.abs)
    restored.pipeline.register("probe", np.abs)
    assert restored.pipeline.known("probe")


def test_statistic_alias_cannot_replace_density_numerator(extension_registry):
    with pytest.raises(ValueError, match="sum"):

        class SumAlias(Mean):
            example_name = "probe_sum"

            @classmethod
            def valid(cls, key):
                return cls(key) if key in ("sum", cls.example_name) else None

    assert extension_registry.stat.get("probe_sum") is None
    assert extension_registry.pipeline.parse("mass.sum") is not None


@pytest.mark.parametrize("key", ["mass.probe.mean@w.density", "mass.abs.probe", "extra.column", "bad name", ""])
@pytest.mark.parametrize("overwrite", [False, True])
def test_non_identifier_columns_are_rejected_before_pipeline_registration(extension_registry, key, overwrite):
    def custom(grid):
        return 2 * grid["count"]

    local = BinsRegistry()
    for register in (BinNDResult.derived, local.register_derived):
        with pytest.raises(ValueError, match="identifier"):
            register(key, overwrite=overwrite)(custom)
    assert not local.derived_keys()
    assert extension_registry.definition(key) is None
    local.pipeline.register("probe", np.abs)
    assert local.pipeline.known("probe")
    assert not extension_registry.pipeline.known("probe")


def test_statistic_matcher_cannot_claim_density(extension_registry):
    with pytest.raises(ValueError, match="density"):

        class DensityAlias(Mean):
            example_name = "probe_density_alias"

            @classmethod
            def valid(cls, key):
                return cls(key) if key in ("density", cls.example_name) else None

    assert extension_registry.pipeline.parse("mass.density") is None


def test_change_measure_invalidates_indirect_and_family_queries():
    @Bin1D.derived("twice_number_density_probe")
    def direct(b):
        return 2 * b["number_density"]

    grid = Bin1D("rxy", edges=[0, 1, 2])(particles())
    for target in (grid, grid.star):
        target["twice_number_density_probe"]
    grid.axes.set_measure_type("rxy", "linear")
    for target in (grid, grid.star):
        np.testing.assert_array_equal(target["number_density"], [2, 1])
        np.testing.assert_array_equal(target["twice_number_density_probe"], [4, 2])


def test_mixed_batch_checks_an_extension_once_per_selection_and_rechecks_on_read(monkeypatch):
    registry = DEFAULT_REGISTRY.derived
    registry.keys(BinNDResult)  # Keep shipped declarations when restoring the test registry.
    monkeypatch.setitem(registry._specs, BinNDResult, registry._specs[BinNDResult].copy())
    checks = []
    enabled = True

    def available(grid):
        checks.append(grid)
        return enabled

    @BinNDResult.derived("probe_local_count", condition=available)
    def local_count(grid):
        return 2 * grid["count"]

    root = Bin1D("rxy", edges=[0, 1, 2])(particles())
    subset = root[np.array([True, False, True])]
    keys = ("mass.mean", "probe_local_count", "measure", "mass.p50")
    result = subset.query(*keys, method="inverted_cdf")
    assert list(result) == list(keys)
    assert checks == [subset]
    assert result["measure"] is root["measure"]
    np.testing.assert_array_equal(result["probe_local_count"], [2, 2])
    assert result["mass.p50"] is subset.queries.explicit("mass", "median", method="inverted_cdf")
    assert result["probe_local_count"] is subset["probe_local_count"]
    assert checks == [subset, subset]

    enabled = False
    with pytest.raises(KeyError, match="probe_local_count"):
        subset["probe_local_count"]
    assert checks == [subset, subset, subset]


def test_batch_fallback_uses_the_same_extension_parser_as_a_single_query(monkeypatch):
    from pynbodyext.calculate.bins.extensions import BinExtensionRegistry

    class AliasRegistry(BinExtensionRegistry):
        @staticmethod
        def parse_pipeline_key(key):
            return BinExtensionRegistry.parse_pipeline_key("mass.sum" if key == "total_mass" else key)

    monkeypatch.setattr(BinNDResult, "_extensions", AliasRegistry(DEFAULT_REGISTRY.derived))
    grid = Bin1D("rxy", edges=[0, 1, 2])(particles())
    result = grid.query("total_mass", "mass.mean")
    assert result["total_mass"] is grid["total_mass"]
    np.testing.assert_array_equal(result["total_mass"], [4, 5])


def test_custom_scope_can_share_a_registered_field_with_subsets(monkeypatch):
    from pynbodyext.calculate.bins.extensions import BinExtensionRegistry

    class RootCountRegistry(BinExtensionRegistry):
        def query_scope(self, owner, key):
            return "geometry" if key == "count" else super().query_scope(owner, key)

    monkeypatch.setattr(BinNDResult, "_extensions", RootCountRegistry(DEFAULT_REGISTRY.derived))
    root = Bin1D("rxy", edges=[0, 1, 2])(particles())
    subset = root[np.array([True, False, True])]
    assert subset.query("count")["count"] is root["count"]
    np.testing.assert_array_equal(subset["mass.sum"], [1, 5])


def test_overwriting_unversioned_query_cannot_reuse_a_recipe_or_cached_array():
    @BinNDResult.derived("manual_override_probe")
    def first(b):
        return b["count"] * 2

    axis = Bin1D("rxy", edges=[0, 1, 2])
    old = axis.with_active(["manual_override_probe"])
    before = old.to_signature()
    grid = old(particles())

    @BinNDResult.derived("manual_override_probe", overwrite=True)
    def second(b):
        return b["count"] * 3

    assert before.hash != axis.with_active(["manual_override_probe"]).to_signature().hash
    assert not before.stable
    with pytest.raises(ValueError, match="manual_override_probe"):
        old(particles())
    np.testing.assert_array_equal(grid["manual_override_probe"], [6, 3])


def test_subclass_does_not_inherit_kernel_support():
    class TwiceMeanProbe(Mean):
        example_name = "probe_twice_mean"

        @classmethod
        def valid(cls, key):
            return cls(key) if key == cls.example_name else None

        def vectorized_call(self, *args):
            return 2 * super().vectorized_call(*args)

    grid = (Bin1D("x", 0, 2, 2) @ Bin1D("y", -0.5, 0.5, 1))(particles())
    np.testing.assert_array_equal(grid["mass.probe_twice_mean"][:, 0], [4, 10])
    with pytest.raises(NotImplementedError, match="probe_twice_mean"):
        grid.sph_render["mass.probe_twice_mean"]


def test_external_extensions_replay_conditions_discovery_and_cache():
    from pynbodyext.calculate import derived, statistic

    @statistic(version=2)
    def probe_spread(values):
        return np.ptp(values)

    @derived(version=3, axis="rxy", ndim=1, requires=("mass.probe_spread",))
    def probe_large(grid, *, threshold: float = 0.0):
        return grid["mass.probe_spread"] > threshold

    axis = Bin1D("rxy", edges=[0, 1, 2, 3])
    query = probe_large(threshold=3)
    assert {"probe_large", "A2", "toomre_q_star"} <= set(axis.queries.names())
    assert "probe_large" not in Bin1D("x", alias="rxy").queries.names()
    assert "A2" not in (axis @ Bin1D("y")).queries.names()
    plan = axis.with_active([query, "probe_large"])
    sig = plan.to_signature()
    assert sig.stable and sig.constructible
    rebuilt = calculator_from_signature(sig.to_json())
    assert rebuilt.to_signature().hash == sig.hash
    grid = rebuilt(particles())
    assert grid.queries.describe(query)["version"] == 3
    assert grid["probe_large"] is grid[probe_large()]
    np.testing.assert_array_equal(grid["probe_large"], [True, False, False])
    np.testing.assert_array_equal(grid[query], [False, False, False])
    spread = grid["mass.probe_spread"]
    np.testing.assert_allclose(spread.in_units("Msol"), [2, 0, np.nan])
    assert grid.stat("mass", "probe_spread") is spread
    with pytest.raises(ValueError, match="weight"):
        grid["mass.probe_spread@mass"]
    other = Bin1D("x", alias="rxy", edges=[0, 2])(particles())
    assert "probe_large" not in other.queries.names()
    with pytest.raises((KeyError, ValueError), match="rxy"):
        other[query]
    with pytest.raises(TypeError, match="probe_large"):
        grid[probe_large]


def test_registered_dependency_cycles_and_reserved_names_are_rejected():
    from pynbodyext.calculate import derived, statistic

    @derived(version=1, requires=("probe_loop_b",))
    def probe_loop_a(grid):
        return grid["probe_loop_b"]

    @derived(version=1, requires=("probe_loop_a",))
    def probe_loop_b(grid):
        return grid["probe_loop_a"]

    grid = Bin1D("rxy", edges=[0, 2])(particles())
    with pytest.raises(ValueError, match="probe_loop_a.*probe_loop_b.*probe_loop_a"):
        grid["probe_loop_a"]

    with pytest.raises((KeyError, ValueError), match="p16"):
        statistic(name="p16", version=1)(np.ptp)

    with pytest.raises((KeyError, ValueError), match="mass.sum"):
        derived(name="mass.sum", version=1)(lambda g: g["count"])


def test_declared_inputs_read_only_and_particle_ids_aligned():
    from pynbodyext.calculate import derived

    @derived(version=1, particles=("mass",), requires=("count",))
    def probe_member_mass(grid):
        assert not grid["count"].flags.writeable
        assert not grid.particles["mass"].flags.writeable
        assert not grid.particle_bin.flags.writeable
        with pytest.raises(KeyError, match="requires"):
            grid["mass.sum"]
        return np.bincount(grid.particle_bin, weights=grid.particles["mass"], minlength=grid.nbins)

    grid = Bin1D("rxy", edges=[0, 1])(particles())
    np.testing.assert_array_equal(grid[probe_member_mass()], [4])


def test_spatial_smoothing_requires_explicit_strategy_and_view_honors_measure_changes():
    from pynbodyext.calculate import derived, statistic

    def reduce_pairs(values, bins, weights, nbins):
        return np.bincount(bins, weights=weights * values, minlength=nbins)

    @statistic(version=1, sph=reduce_pairs)
    def probe_kernel_mass(values, weights):
        return values.sum() if weights is None else np.sum(values * weights)

    @derived(version=1, requires=("mass.probe_kernel_mass",), allow_sph=True)
    def probe_scaled(grid, *, factor=2):
        return factor * grid["mass.probe_kernel_mass"]

    xy = Bin1D("x", 0, 2, 4) @ Bin1D("y", -1, 1, 4)
    grid = xy(particles())
    view = grid.sph_render
    np.testing.assert_allclose(view[probe_scaled(factor=3)], view["mass.probe_kernel_mass"] * 3)
    previous = view["mass.density"]
    grid.axes.set_measure_type("x", "annulus")
    assert view["mass.density"] is not previous
    np.testing.assert_allclose(view["mass.density"], view["mass.sum"] / grid["measure"])


def test_weighted_batch_units_defaults_and_empty_bins():
    from pynbodyext.calculate import statistic

    def reduce(values, bins, weights, nbins):
        return np.bincount(bins, weights=values * weights, minlength=nbins)

    @statistic(version=2, units=lambda u, w: u * w if w is not None else u, batch=reduce)
    def probe_weighted(values, weights):
        return np.sum(values * weights)

    test_axis = Bin1D("rxy", edges=[0, 1, 2, 3])
    plan = test_axis["mass.probe_weighted@mass"]
    rebuilt = calculator_from_signature(plan.to_signature().to_json())
    assert plan.to_signature().hash == rebuilt.to_signature().hash
    expected = [probe_weighted(np.array([1, 3]), np.array([1, 3])), 25, np.nan]
    np.testing.assert_allclose(rebuilt(particles()).in_units("Msol^2"), expected)


def test_preflight_checks_registered_dependencies_before_replay(monkeypatch):
    from dataclasses import replace

    from pynbodyext.calculate import derived
    from pynbodyext.calculate.nodes.recipes import validate_recipe_types

    @derived(version=1, requires=("mass.sum",))
    def probe_replay_mass(grid):
        return grid["mass.sum"]

    @derived(version=1, requires=("probe_replay_mass",))
    def probe_replay_total(grid):
        return grid["probe_replay_mass"]

    axis = Bin1D("rxy", edges=[0, 1, 2])
    signature = axis.with_active(["probe_replay_total"]).to_signature()
    validate_recipe_types(signature)
    bucket = DEFAULT_REGISTRY.derived._specs[BinNDResult]
    monkeypatch.setitem(bucket, "probe_replay_mass", replace(bucket["probe_replay_mass"], version=2))
    with pytest.raises(ValueError, match="probe_replay_total"):
        validate_recipe_types(signature)
    with pytest.raises(ValueError, match="probe_replay_total"):
        calculator_from_signature(signature.to_json())


def test_pipeline_transform_overwrite_invalidates_results_and_old_signatures():
    from pynbodyext.calculate.bins import register_pipeline_transform

    name = "probe_transform"
    key = f"mass.{name}.sum"
    register_pipeline_transform(name, lambda values: 2 * values)
    old = Bin1D("rxy", edges=[0, 1, 2]).with_active([key])
    grid = old(particles())
    np.testing.assert_array_equal(grid[key], [8, 10])
    register_pipeline_transform(name, lambda values: 3 * values, overwrite=True)
    np.testing.assert_array_equal(grid[key], [12, 15])
    with pytest.raises(ValueError, match="probe_transform"):
        old(particles())


def test_manual_column_alias_and_source_survive_archive(extension_registry):
    from pynbodyext.calculate.store.codec import ValueCodec

    @BinNDResult.derived("alias_mass")
    def alias(model):
        return model["mass.sum"]

    grid = Bin1D("x", edges=[0, 1, 2])(particles())
    assert grid["alias_mass"] is grid["mass.sum"]
    codec = ValueCodec(portable_only=True)
    restored = codec.decode(codec.encode(grid))
    for key in ("mass.sum", "alias_mass"):
        np.testing.assert_array_equal(restored[key], grid[key])
        assert restored[key].units == grid[key].units
        assert restored[key].field == grid[key].field
        assert restored[key].mode == grid[key].mode
        assert restored[key].provenance == grid[key].provenance


@pytest.mark.parametrize("alias, canonical", [
    ("density", "mass.sum.density"), ("mass.density", "mass.sum.density"), ("count.density", "count.sum.density")
])
def test_explicit_density_alias_can_be_saved_with_canonical_name(alias, canonical):
    from pynbodyext.calculate.store.codec import ValueCodec

    grid = Bin1D("x", edges=[0, 1, 2])(particles())
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(grid.select(alias, canonical)))
    for key in (alias, canonical):
        np.testing.assert_array_equal(saved[key], grid[key])
        assert saved[key].units == grid[key].units
        assert saved[key].name == canonical
