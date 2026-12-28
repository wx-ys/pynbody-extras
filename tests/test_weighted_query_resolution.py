"""Labels, typed cache identity and replay agree across weighted query entry points."""

from unittest.mock import patch

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate import Bin1D, ValueCodec
from pynbodyext.calculate.bins import _query_engines
from pynbodyext.calculate.bins.extensions import encode_key
from pynbodyext.calculate.bins.statistics import PIPELINE_PARSER, parse_pipeline_key, register_pipeline_transform

CODEC = ValueCodec(portable_only=True)


def particles():
    sim = pynbody.new(gas=2)
    sim["pos"] = SimArray([[0, 0, -0.5], [0, 0, 0.5]], "kpc")
    sim["v"] = SimArray([-1.0, 3.0], "km s^-1")
    sim["v.abs"] = SimArray([100.0, 200.0], "km s^-1")
    sim["w.density"] = SimArray([3.0, 1.0], "Msol kpc^-3")
    sim["mass"] = SimArray([1.0, 3.0], "Msol")
    return sim


def bins():
    return Bin1D("x", edges=[-1, 1])(particles())


@pytest.mark.parametrize("literal_first", [False, True])
def test_archive_distinguishes_literal_fields_from_transforms(literal_first):
    grid = bins()
    if literal_first:
        grid.stat("v.abs", "mean")
    transformed = grid["v.abs.mean"]
    literal = grid.stat("v.abs", "mean")
    assert transformed.item() == 2 and literal.item() == 150
    saved = CODEC.decode(CODEC.encode(grid))
    assert saved["v.abs.mean"].item() == 2
    assert saved[literal.name].item() == 150
    assert saved[literal.name].field == "v.abs"
    assert saved["v.abs.mean"].field == "v"
    assert set(saved.keys()) == {"v.abs.mean", literal.name}


def test_explicit_dotted_transform_cannot_shadow_a_registered_pipeline(monkeypatch):
    # Keep local callbacks out of other tests' public registry and its serialized copies.
    monkeypatch.setattr(PIPELINE_PARSER, "_transforms", PIPELINE_PARSER._transforms.copy())
    monkeypatch.setattr(PIPELINE_PARSER, "versions", PIPELINE_PARSER.versions.copy())
    grid = bins()
    name = "probe_priority_scale"
    register_pipeline_transform(name, lambda v: 2 * v)
    register_pipeline_transform(f"{name}.abs", lambda v: 3 * v)
    explicit = grid.stat("v", "mean", transforms=[f"{name}.abs"])
    key = f"v.{name}.abs.mean"
    assert grid[key].item() == 4
    assert explicit.item() == 3
    saved = CODEC.decode(CODEC.encode(grid))
    assert saved[key].item() == 4
    assert saved[explicit.name].item() == 3


def test_anonymous_weight_marker_cannot_shadow_a_real_weight():
    sim = particles()
    sim["<callable>"] = np.array([3.0, 1.0])
    grid = Bin1D("x", edges=[-1, 1])(sim)
    indirect = grid.stat("v", "mean", weight=lambda gas: gas["mass"])
    key = "v.mean@<callable>"
    assert grid[key].item() == 0
    saved = CODEC.decode(CODEC.encode(grid))
    assert saved[key].item() == 0
    assert saved[indirect.name].item() == 2


def test_multiple_anonymous_weight_functions_retain_distinct_saved_columns():
    grid = bins()

    def mass(sim):
        return sim["mass"]

    first = grid.stat("v", "mean", weight=mass)
    second = grid.stat("v", "mean", weight=lambda sim: sim["w.density"])
    assert first is grid.stat("v", "mean", weight=mass)
    saved = CODEC.decode(CODEC.encode(grid))
    assert saved[first.name].item() == 2
    assert saved[second.name].item() == 0


def test_old_label_collision_is_explicit_on_read():
    grid = bins()
    grid.stat("v.abs", "mean")
    grid["v.abs.mean"]
    payload = CODEC.encode(grid)
    by_field = {record["field"]: record for record in payload["fields"].values()}
    by_field["v.abs"]["name"] = "v.abs.mean"
    payload["fields"] = {"v.abs.mean": by_field["v.abs"], "v.abs.mean#2": by_field["v"]}
    with pytest.raises(ValueError, match="Ambiguous saved field"):
        CODEC.decode(payload)


@pytest.mark.parametrize("token", ["med", "median", "p50", "p50.0", "P50", "p050"])
def test_alias_label_and_units_survive_cached_reads(token):
    grid = bins()
    key = f"v.{token}@mass"
    first = grid[key]
    regular = grid["v.p50@mass"]
    assert regular.name == "v.p50@mass"
    assert first is grid[key] and first.name == key
    assert first.units == regular.units
    saved = CODEC.decode(CODEC.encode(grid))
    assert set(saved.keys()) == {key, "v.p50@mass"}
    assert saved[key].item() == saved["v.p50@mass"].item() == 1


def test_aliases_execute_one_percentile_and_preserve_output_names():
    grid = bins()
    keys = [f"v.{token}@mass" for token in ("med", "median", "p50", "p50.0", "P50", "p050")]
    with patch.object(_query_engines, "_indexed_percentile", wraps=_query_engines._indexed_percentile) as run:
        assert [grid[key].name for key in keys] == keys
    assert run.call_count == 1
    assert grid.cache.num_cached == 1
    request = viz.view(viz.Camera([0] * 3, [0, 0, 1], 1, 2, 1)).query(*keys)
    assert request.projections == tuple((key, "p50", "v", "mass") for key in keys)


def test_dotted_weight_resolves_before_density_and_retains_plugin_versions(monkeypatch):
    monkeypatch.setattr(PIPELINE_PARSER, "_transforms", PIPELINE_PARSER._transforms.copy())
    monkeypatch.setattr(PIPELINE_PARSER, "versions", PIPELINE_PARSER.versions.copy())
    key = "v.mean@w.density"
    axis = Bin1D("x", edges=[-1, 1])
    info = axis.queries.describe(key)
    assert info["field"] == "v" and info["weight"] == "w.density"
    assert "requires" not in info
    assert axis[key](particles()).item() == 0
    name = "weight_name_priority_probe"
    register_pipeline_transform(name, lambda v: 2 * v)
    bound = encode_key(f"v.{name}.mean@w.density")
    assert len(bound[-1]) == 1  # one transform and no density dependencies
    assert bound[1] == f"v.{name}.mean@w.density"


@pytest.mark.parametrize(
    ("token", "canonical", "method"), [("median", "p50", "legacy"), ("ICDF050.0", "icdf50", "inverted_cdf")]
)
def test_percentile_identity_is_available_before_and_after_replay(token, canonical, method):
    key = f"v.{token}@mass"
    grid = bins()
    info = grid.queries.describe(key)
    assert info["statistic"] == canonical
    assert info["percentile"] == 50 and info["method"] == method
    grid[key]
    column = CODEC.decode(CODEC.encode(grid))[key]
    assert column.provenance["percentile"] == 50 and column.provenance["method"] == method


def test_description_rejects_an_unsupported_weight_without_loading_a_field():
    with pytest.raises(ValueError, match="weight"):
        Bin1D("x", nbins=1).queries.describe("v.min@mass")


@pytest.mark.parametrize("key", [".mean", "v..mean", "v.mean@ ", "v.mean@w@w", "v .mean", "v.p100.000000000000001"])
def test_invalid_syntax_rejected_before_describing_or_observing(key):
    assert parse_pipeline_key(key) is None
    with pytest.raises(KeyError):
        bins().queries.describe(key)
    with pytest.raises(ValueError):
        viz.view(viz.Camera([0] * 3, [0, 0, 1], 1, 2, 1)).query(key)


@pytest.mark.parametrize(
    "weight",
    [np.ma.array([1.0, 3.0], mask=[False, True]), [SimArray(1.0, "kg"), SimArray(3.0, "g")], [1.0, np.ma.masked]],
)
def test_invalid_weight_metadata_cannot_be_stripped_by_cache_or_callable(weight):
    grid = bins()
    plain = grid.stat("v", "mean", weight=np.array([1.0, 3.0]))
    for source in (weight, lambda sim: weight):
        with pytest.raises(ValueError, match="mask|unit"):
            grid.stat("v", "mean", weight=source)
    assert plain.item() == 2
    assert grid.cache.num_cached == 1


def test_callable_weight_shares_array_shape_validation():
    with pytest.raises(ValueError, match="one weight per particle"):
        bins().stat("v", "mean", weight=lambda sim: np.ones(3))


@pytest.mark.parametrize("stat", ["p50", "abs.median", "disp", "mean", "rms"])
def test_signed_weights_are_supported_only_for_totals(stat):
    sim = particles()
    sim["sign"] = np.array([-1.0, 2.0])
    grid = Bin1D("x", edges=[-1, 1])(sim)
    assert grid["v.sum@sign"].item() == 7
    with pytest.raises(ValueError, match="nonnegative"):
        grid[f"v.{stat}@sign"]
    positive = Bin1D("z", edges=[0, 1])(sim)
    assert np.isfinite(positive[f"v.{stat}@sign"]).all()


def test_batch_reuses_cache_and_computes_each_missing_statistic_once():
    from pynbodyext.calculate.bins.builtins import reductions

    grid = bins()
    earlier = grid["v.abs.mean@mass"]
    keys = ["v.abs.mean@mass", "v.abs.median@mass", "v.abs.P50@mass", "v.abs.sum@mass"]
    with patch.object(reductions, "grouped_statistics", wraps=reductions.grouped_statistics) as reduce:
        result = grid.query(*keys)
        assert result[keys[0]] is earlier
        assert list(result) == keys
        assert [col.name for col in result.values()] == keys
        assert [col.item() for col in result.values()] == [2.5, 2.0, 2.0, 10.0]
        assert all(result[key] is grid[key] for key in keys)
        assert grid.query(*keys)[keys[1]] is result[keys[1]]
        assert result[keys[-1]].units == earlier.units * grid.sim["mass"].units
    assert reduce.call_count == 1
    assert len(reduce.call_args.args[0]) == 2
