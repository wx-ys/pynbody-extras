"""Co-located samples, labelled groups and additive conditional distributions."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import (
    ConditionalDistribution,
    ParticleClumps,
    ParticleDeposit,
    ParticleExtrema,
    conditional_distribution,
    sample_at_extrema,
)


@pytest.fixture
def particles():
    s = pynbody.new(gas=6)
    s["pos"] = SimArray([[0.1, 0, 0], [0.2, 0, 0], [0.25, 0, 0], [1.5, 0, 0], [1.6, 0, 0], [3, 0, 0]], "kpc")
    s["mass"] = SimArray([1, 2, 3, 4, 6, 9], "Msol")
    s["temp"] = SimArray([10.0, 100, 100, 10, 200, 9000], "K")
    s["rho"] = SimArray([1.0, 3, 3, 4, 1, 2], "Msol kpc^-3")
    s["metals"] = SimArray([0.3, np.nan, 0.1, 0.5, 0.7, 0.8], "1")
    s["iord"] = np.array([2**63 + 1, 2**63 + 29, 2**63 + 11, 3, 4, 5], dtype=np.uint64)
    return s


def replay(node, sim):
    codec = ValueCodec(portable_only=True)
    return codec.decode(codec.encode(CalculatorBase.from_key(node.signature_key)(sim)))


def test_extrema_same_record_exact_ids_ties_and_empty_bins(particles):
    bins = Bin1D("x", edges=[0, 1, 2, 2.5]) @ Bin1D("temp", edges=[1, 50, 1000])
    node = ParticleExtrema(bins, "rho", fields=("pos", "vel", "temp", "metals"))
    particles["vel"] = SimArray(np.arange(18).reshape(6, 3) * 1000, "m s^-1")
    out = replay(node, particles)
    np.testing.assert_array_equal(out["index"], [[0, 1], [3, 4], [-1, -1]])
    np.testing.assert_array_equal(out["tie_count"], [[1, 2], [1, 1], [0, 0]])
    assert not out["valid"][2].any()
    assert int(out["id"][0, 1]) == 2**63 + 29
    assert out["id"].dtype == np.uint64
    np.testing.assert_allclose(out["fields"]["pos"][0, 1].in_units("pc"), [200, 0, 0])
    np.testing.assert_allclose(out["fields"]["vel"][0, 1].in_units("km s^-1"), [3, 4, 5])
    assert np.isnan(out["fields"]["metals"][0, 1])
    assert np.isnan(out["fields"]["pos"][2]).all()


def test_extrema_multiple_clump_levels_and_pipeline(particles):
    groups = ParticleClumps("0.3 kpc", density_thresholds=[1, 3], min_particles=1)
    node = ParticleExtrema(groups, "temp", mode="min", fields=("rho",))
    result = replay(Pipeline({"groups": groups, "minima": node}), particles)
    out = result["minima"]
    tree = result["groups"]
    np.testing.assert_array_equal(out["group_id"], np.arange(1, 6))
    for i, level in enumerate(tree["level"]):
        members = np.where(tree["labels"][level] == i + 1)[0]
        best = members[np.argmin(particles["temp"][members])]
        assert out["index"][i] == best
        assert out["fields"]["rho"][i] == particles["rho"][best]


def test_labelled_extrema_missing_values_and_sparse_ids(particles):
    ids = np.array([0, 2**63 + 3, 10, 10, 20], dtype=np.uint64)
    result = sample_at_extrema([100, np.nan, np.nan, 1, np.inf], ids, {"x": np.arange(5)})
    assert result["group_id"].tolist() == [10, 20, 2**63 + 3]
    np.testing.assert_array_equal(result["index"], [3, -1, -1])
    np.testing.assert_array_equal(result["fields"]["x"], [3, 0, 0])
    assert np.isnan(result["value"][1:]).all()
    none = sample_at_extrema([], np.array([], dtype=int))
    assert not len(none["index"])
    out = ParticleExtrema(Bin1D("x", edges=[0, 1, 2]), "metals", id_field=None)(particles)
    np.testing.assert_array_equal(out["index"], [0, 4])
    assert "id" not in out


def test_exact_list_ids_and_integer_targets(particles):
    big = 2**63 + 13
    out = sample_at_extrema([2, 3, 4], [0, big, big], ids=[0, big, big + 1])
    assert out["group_id"].tolist() == [big]
    assert out["id"].tolist() == [big + 1]
    particles["parent_id"] = np.array([big, big + 1, big + 1, 0, 1, 2], dtype=np.uint64)
    node = ParticleExtrema(Bin1D("x", edges=[0, 1]), "parent_id", fields=("parent_id",), id_field=None)
    result = replay(node, particles)
    assert result["index"][0] == 1 and result["tie_count"][0] == 2
    assert int(result["fields"]["parent_id"][0]) == big + 1


def test_deposit_distribution_only_accepts_scalar_sums(particles):
    bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[-1, 1])
    node = ConditionalDistribution("x", field="values", source=ParticleDeposit(bins, method="ngp"))
    np.testing.assert_allclose(replay(node, particles)["fraction"][:, 0], [6 / 16, 10 / 16])
    for field, deposit in [
        ("density", ParticleDeposit(bins)),
        ("values", ParticleDeposit(bins, "temp", weight_field="mass")),
        ("values", ParticleDeposit(bins, "pos")),
    ]:
        with pytest.raises(ValueError, match="additive"):
            ConditionalDistribution("x", field=field, source=deposit)(particles)


def test_extrema_invalid_alignment():
    for bad in [np.zeros(4, dtype=int), [1, -1, 0]]:
        with pytest.raises(ValueError, match="label per member"):
            sample_at_extrema([1, 2, 3], bad)
    with pytest.raises(ValueError, match="integer IDs"):
        sample_at_extrema([1, 2, 3], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        sample_at_extrema([1, 2, 3], [1, 1, 1], {"u": np.ones(2)})
    with pytest.raises(ValueError):
        sample_at_extrema([1, 2, 3], [1, 2, 3], ids=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        sample_at_extrema([1, 2, 3], [1, 2, 3], mode="both")


def test_bin_distribution_replay_empty_cells_and_units(particles):
    bins = Bin1D("x", edges=[0, 1, 2, 2.5]) @ Bin1D("temp", edges=[1, 50, 100, 1000])
    result = bins(particles)
    assert np.isnan(result["mass.sum"][0, 1])
    a = conditional_distribution(result["mass.sum"], "temp", threshold="100 K")
    b = replay(ConditionalDistribution("temp", field="mass.sum", threshold="100 K", source=bins), particles)
    for r in [a, b]:
        np.testing.assert_allclose(r["total"].in_units("Msol"), [6, 10, 0])
        np.testing.assert_allclose(r["fraction"][0], [1 / 6, 0, 5 / 6])
        np.testing.assert_allclose(r["above_fraction"], [5 / 6, 0.6, np.nan])
        np.testing.assert_allclose(r["forward"][1], [0.4, 0.4, 1])
        np.testing.assert_allclose(r["reverse"][1], [1, 0.6, 0.6])
        assert np.isnan(r["fraction"][2]).all()
        np.testing.assert_allclose(r["density"].in_units("K^-1")[1], [0.4 / 49, 0, 0.6 / 900])
    with pytest.raises(ValueError, match="additive"):
        conditional_distribution(result["temp.mean"], "x")


def test_weighted_conditional_means_and_log_width():
    w = SimArray(np.array([1.0, 0.0, 3.0])[None, :, None], "Msol")
    sums = SimArray(np.array([-2.0, 0.0, 30.0])[None, :, None], "km s^-1 Msol")
    a = conditional_distribution(
        w, -2, SimArray([10, 100, 1000, 1e5], "K"), per_dex=True, numerator=sums, threshold=100
    )
    np.testing.assert_allclose(a["density"][0, :, 0], [0.25, 0, 0.375])
    np.testing.assert_allclose(a["forward_sum"].in_units("Msol")[0, :, 0], [1, 1, 4])
    np.testing.assert_allclose(a["forward_mean"].in_units("km s^-1")[0, :, 0], [-2, -2, 7])
    np.testing.assert_allclose(a["reverse_mean"][0, :, 0], [7, 10, 10])
    np.testing.assert_allclose(a["above_fraction"], [[0.75]])
    assert a["density"].units.is_dimensionless()


@pytest.mark.parametrize(
    "extra", [{"threshold": 1.5}, {"axis": 2}, {"per_dex": True}, {"numerator": [1, 3, 1]}, {"numerator": [1, 2]}]
)
def test_conditional_invalid_geometry_or_means(extra):
    kw = {"axis": 0, "edges": [0, 1, 2, 3], **extra}
    with pytest.raises(ValueError):
        conditional_distribution([1, 0, 1], **kw)


def test_conditional_physical_edges_and_weights_survive_detachment(particles):
    particles.properties.update(a=0.25, h=0.5)
    particles["pos"].units = "kpc a h^-1"
    particles["mass"].units = "Msol h^-1"
    bins = Bin1D("x", edges=[0, 1, 2])
    node = ConditionalDistribution("x", source=bins, threshold="500 pc")
    out = replay(node, particles)
    np.testing.assert_allclose(out["edges"].in_units("kpc"), [0, 0.5, 1])
    np.testing.assert_allclose(out["total"].in_units("Msol"), 32)
    np.testing.assert_allclose(out["above_fraction"], 10 / 16)


def test_conditional_occupied_nan_and_mask_rejected(particles):
    for bad in [[np.nan, 0], [0, -1], np.ma.array([1.0, 2], mask=[0, 1])]:
        with pytest.raises(ValueError):
            conditional_distribution(bad, 0, [0, 1, 2])
    a = Bin1D("x", edges=[0, 1, 2])(particles)["mass.sum"]
    a[0] = np.nan
    with pytest.raises(ValueError):
        conditional_distribution(a, "x")
