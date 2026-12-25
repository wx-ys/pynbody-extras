"""Cross-path contracts for plugin identity, cache entries and particle reductions."""

from dataclasses import replace

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, BinNDResult, CalculatorBase, ValueCodec, derived
from pynbodyext.calculate.bins import register_pipeline_transform
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY


@pytest.fixture(autouse=True)
def isolate_local_query_plugins(monkeypatch):
    """Local callbacks must not leak into other tests' pickled registries."""
    pipeline = DEFAULT_REGISTRY.pipeline
    monkeypatch.setattr(pipeline, "_transforms", pipeline._transforms.copy())
    monkeypatch.setattr(pipeline, "versions", pipeline.versions.copy())
    bucket = DEFAULT_REGISTRY.derived._specs
    monkeypatch.setitem(bucket, BinNDResult, bucket[BinNDResult].copy())


def particles():
    sim = pynbody.new(star=3)
    sim["pos"] = SimArray([[0.2, 0, 0], [0.5, 0, 0], [1.5, 0, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 3.0, 5.0], "Msol")
    sim["smooth"] = SimArray([0.3, 0.3, 0.3], "kpc")
    return sim


def axis():
    return Bin1D("x", edges=[0, 1, 2, 3])


def test_weighted_array_cannot_replace_plain_query_in_an_archive():
    grid = axis()(particles())
    weighted = grid.stat("mass", "mean", weight=np.array([1.0, 3.0, 5.0]))
    plain = grid["mass.mean"]
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(grid))
    np.testing.assert_allclose(saved["mass.mean"], [2.0, 5.0, np.nan])
    assert plain.name != weighted.name
    np.testing.assert_allclose(saved[weighted.name], weighted)


def test_explicit_weight_content_and_units_are_part_of_the_cache_key():
    grid = axis()(particles())
    w = SimArray([1.0, 3.0, 1.0], "g")
    first = grid.stat("mass", "sum", weight=w)
    w[:] = [3.0, 1.0, 1.0]
    second = grid.stat("mass", "sum", weight=w)
    np.testing.assert_allclose(first, [10.0, 5.0, np.nan])
    np.testing.assert_allclose(second, [6.0, 5.0, np.nan])
    w.units = "kpc"
    third = grid.stat("mass", "sum", weight=w)
    assert second.units != third.units


def test_ephemeral_apply_callables_do_not_reuse_identity():
    grid = axis()(particles())
    actual = [grid.queries.apply(lambda sub, n=i: n + len(sub))[0] for i in range(16)]
    np.testing.assert_allclose(actual, np.arange(16) + 2)


@pytest.mark.parametrize("stat", ["mean", "rms", "disp"])
def test_zero_weight_is_undefined_without_dividing_by_zero(stat):
    grid = axis()(particles())
    with np.errstate(all="raise"):
        answer = grid.stat("mass", stat, weight=np.array([0.0, 0.0, 2.0]))
        with pytest.raises(ValueError, match="nonnegative"):
            grid.stat("mass", stat, weight=np.array([1.0, -1.0, 2.0]))
    assert np.isnan(answer[[0, 2]]).all()


def test_decimal_percentile_is_one_token_in_eager_and_explicit_statistics():
    q = "mass.abs.p12.5"
    plan = axis().with_active([q])
    grid = CalculatorBase.from_key(plan.signature_key)(particles())
    np.testing.assert_allclose(grid[q], [1.25, 5.0, np.nan])
    assert grid[q] is grid.stat("mass", "p12.5", transforms=["abs"])


def test_custom_transform_cannot_hide_behind_density_in_a_signed_recipe():
    name = "probe_identity_density_scale"
    register_pipeline_transform(name, lambda a: 2 * a)
    key = f"mass.{name}.density"
    plan = axis().with_active([key])
    grid = plan(particles())
    np.testing.assert_allclose(grid[key], [8.0, 10.0, np.nan])
    register_pipeline_transform(name, lambda a: 3 * a, overwrite=True)
    np.testing.assert_allclose(grid[key], [12.0, 15.0, np.nan])
    with pytest.raises(ValueError, match=name):
        plan(particles())


def test_count_density_canonical_name_is_readable_on_a_fresh_result():
    grid = axis()(particles())
    answer = grid["count.density"]
    np.testing.assert_allclose(axis()(particles())[answer.name], answer)


def test_same_callable_with_conflicting_declarations_does_not_silently_reuse_first():
    def measure(grid):
        return grid["count"]

    options = derived("probe_metadata_contract", version=1, ndim=1, requires=("count",))
    options(measure)
    options(measure)
    with pytest.raises(KeyError, match="probe_metadata_contract"):
        derived("probe_metadata_contract", version=1, ndim=2, requires=("count",))(measure)


def test_bound_builtin_checks_for_replacement_before_execution(monkeypatch):
    plan = axis().with_active(["count"])
    bucket = DEFAULT_REGISTRY.derived._specs[BinNDResult]
    monkeypatch.setitem(bucket, "count", replace(bucket["count"], version=object()))
    with pytest.raises(ValueError, match="count"):
        plan(particles())


def test_radial_legacy_query_never_uses_display_alias_as_a_physical_coordinate():
    fake = Bin1D("x", alias="r", edges=[0, 1, 2])
    assert "vcirc" not in fake.queries.names()
    assert "vcirc" not in fake(particles()).queries.names()


def test_bool_settings_never_collapse_into_integral_settings():
    from pynbodyext.calculate.bins.extensions import encode_key, same_key

    @derived(version=1, requires=("count",))
    def probe_bool_or_integer(grid, *, value=None):
        return grid["count"] * (10 if value is True else 1)

    flag, number = probe_bool_or_integer(value=True), probe_bool_or_integer(value=1)
    assert flag != number
    assert not same_key(encode_key(flag), encode_key(number))
    assert same_key(encode_key(number), encode_key(probe_bool_or_integer(value=1.0)))
    assert same_key("count", "count")
    assert same_key(len, len) and not same_key(len, sum)
    assert not same_key((("nested", (False,)),), (("nested", (0,)),))
    selected = axis().select(flag, number)
    data = CalculatorBase.from_key(selected.signature_key)(particles())
    np.testing.assert_array_equal(data[flag], [20, 10, 0])
    np.testing.assert_array_equal(data[number], [2, 1, 0])


def test_forged_boolean_version_does_not_pass_query_preflight():
    from pynbodyext.calculate.bins.extensions import decode_key, encode_key

    @derived(version=1, requires=("count",))
    def probe_replay_version_type(grid):
        return grid["count"]

    recipe = encode_key(probe_replay_version_type())
    with pytest.raises(ValueError):
        decode_key((*recipe[:2], True, *recipe[3:]))


def test_statistic_subclass_cannot_shadow_parent_or_inherit_an_unrelated_batch(monkeypatch):
    from pynbodyext.calculate.bins.statistics import STAT_REGISTRY, Mean

    monkeypatch.setattr(STAT_REGISTRY, "_classes", list(STAT_REGISTRY._classes))

    class TwiceForIdentity(Mean):
        example_name = "probe_twice_for_identity"

        def __call__(self, arr, weight):
            return 2 * super().__call__(arr, weight)

    grid = axis()(particles())
    np.testing.assert_allclose(grid["mass.mean"], [2, 5, np.nan])
    np.testing.assert_allclose(grid["mass.probe_twice_for_identity"], [4, 10, np.nan])


def test_unversioned_scalar_plugin_cannot_claim_builtin_version_zero(monkeypatch):
    from pynbodyext.calculate.bins.statistics import STAT_REGISTRY, BinStatisticBase

    monkeypatch.setattr(STAT_REGISTRY, "_classes", list(STAT_REGISTRY._classes))
    with pytest.raises(ValueError, match="version"):

        class FalseBuiltin(BinStatisticBase):
            example_name = "probe_reserved_version_zero"
            version = 0


def test_sph_transform_may_not_mutate_the_snapshot():
    def inplace(values):
        values *= 2
        return values

    register_pipeline_transform("probe_safe_inplace", inplace)
    sim = particles()
    grid = (Bin1D("x", 0, 2, 4) @ Bin1D("y", -1, 1, 4))(sim)
    before = sim["mass"].copy()
    doubled = grid.sph_render["mass.probe_safe_inplace.sum"]
    np.testing.assert_array_equal(sim["mass"], before)
    np.testing.assert_allclose(doubled, 2 * grid.sph_render["mass.sum"])


def test_sph_cycles_are_reported_and_leave_the_view_usable():
    @BinNDResult.derived("probe_recursive_sph", allow_sph=True)
    def recursive(grid):
        return grid["probe_recursive_sph"]

    view = (Bin1D("x", 0, 2, 4) @ Bin1D("y", -1, 1, 4))(particles()).sph_render
    with pytest.raises(ValueError, match="cycle"):
        _ = view["probe_recursive_sph"]
    assert view["count"].shape == (4, 4)


def test_density_discovery_uses_the_actual_dependencies_and_smoothing_contract():
    plan = axis()
    grid = plan(particles())
    for owner in (plan, grid):
        for key, numerator in (
            ("density", "mass.sum"),
            ("count.density", "count"),
            ("mass.square.density", "mass.square.sum"),
        ):
            info = owner.queries.describe(key)
            assert info["requires"] == (numerator, "measure")
            assert info["allow_sph"]
            assert info["available"]
    with pytest.raises(KeyError):
        grid.queries.describe("mass.unknown_transform.density")


def test_reusing_legacy_decorator_does_not_reuse_the_opaque_version():
    decorate = BinNDResult.derived("probe_reusable_override", overwrite=True)
    decorate(lambda grid: grid["count"])
    old = axis().with_active(["probe_reusable_override"])
    decorate(lambda grid: grid["count"] * 2)
    new = axis().with_active(["probe_reusable_override"])
    assert old.to_signature().hash != new.to_signature().hash
    with pytest.raises(ValueError):
        old(particles())
