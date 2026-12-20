"""Fixed-boundary reductions of selected particles and disk-backed shards."""

import h5py
import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.bin_statistics import ConditionalDistribution
from pynbodyext.properties.particle_chunks import (
    ChunkedProfile,
    chunked_profile,
    iter_hdf5_particles,
    iter_particle_chunks,
)


@pytest.fixture
def particles():
    s = pynbody.new(gas=8)
    s.properties.update(a=0.25, h=0.5)
    s["pos"] = SimArray(np.zeros((8, 3)), "pc a h^-1")
    s["x"][:] = np.array([-1, 0, 0.5, 1, 1.5, 2, 3, 4]) * 2000
    s["mass"] = SimArray([1, 0, 1, 1, 2, 3, 0, 8], "Msol h^-1")
    s["temp"] = SimArray([10.0, 10, 20, 10, 100, 300, 70, 200], "K")
    s["vel"] = SimArray(np.arange(24, dtype=float).reshape(8, 3), "km s^-1")
    return s


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 23])
def test_particle_bins_same_membership_units_and_population_moments(particles, chunk_size):
    edge = SimArray([0, 1, 2, 3, 3.5], "kpc")
    cols = ("x", "mass", "temp", "vel")
    chunks = iter_particle_chunks(particles, cols, chunk_size=chunk_size)
    data = chunked_profile(chunks, {"x": edge}, cols[1:], weight_field="mass")
    bins = Bin1D("x", edges=np.asarray(edge) * 2000)(particles)
    np.testing.assert_array_equal(data["count"], bins["count"])
    np.testing.assert_array_equal(data["count"], [2, 2, 1, 1])
    np.testing.assert_allclose(data["weight"].in_units("Msol"), [2, 6, 6, 0])
    np.testing.assert_allclose(data["fields"]["mass"]["sum"].in_units("Msol"), [2, 6, 6, 0])
    np.testing.assert_allclose(data["fields"]["temp"]["sum"].in_units("K"), [30, 110, 300, 70])
    np.testing.assert_allclose(data["fields"]["temp"]["weighted_sum"].in_units("K Msol"), [40, 420, 1800, 0])
    np.testing.assert_allclose(data["fields"]["temp"]["mean"].in_units("K"), [20, 70, 300, np.nan])
    np.testing.assert_allclose(data["fields"]["temp"]["m2"].in_units("K^2 Msol"), [0, 10800, 0, 0])
    np.testing.assert_allclose(data["fields"]["temp"]["variance"].in_units("K^2"), [0, 1800, 0, np.nan])
    np.testing.assert_allclose(data["fields"]["temp"]["std"].in_units("K"), np.sqrt([0, 1800, 0, np.nan]))
    np.testing.assert_allclose(data["fields"]["vel"]["mean"].in_units("km s^-1")[1], [11, 12, 13])
    assert data["total_count"] == 8 and data["excluded_count"] == 2


def test_two_axes_preserve_order_boundary_flags_replay_and_chained_queries(particles):
    x = SimArray([0, 1, 2, 3], "kpc")
    axes = {"x": x, "temp": [1, 50, 500]}
    node = ChunkedProfile(axes, ("mass",), weight_field="mass", chunk_size=2, include_rightmost=False)
    x[:] = 0
    axes.clear()
    other = ChunkedProfile(
        {"temp": [1, 50, 500], "x": SimArray([0, 1, 2, 3], "kpc")},
        ("mass",),
        weight_field="mass",
        chunk_size=2,
        include_rightmost=False,
    )
    assert node.signature_key != other.signature_key
    recipe = Pipeline(
        {"profile": node, "hot": ConditionalDistribution("temp", field="weight", source=node, threshold="50 K")}
    )
    codec = ValueCodec(portable_only=True)
    out = codec.decode(codec.encode(CalculatorBase.from_key(recipe.signature_key)(particles)))
    data = out["profile"]
    assert tuple(data["axes"]) == ("x", "temp")
    np.testing.assert_array_equal(data["count"], [[2, 0], [1, 1], [0, 1]])
    np.testing.assert_allclose(data["edges"][0].in_units("kpc"), [0, 1, 2, 3])
    np.testing.assert_allclose(out["hot"]["above_fraction"], [0, 2 / 3, 1])
    np.testing.assert_allclose(data["fields"]["mass"]["sum"], other(particles)["fields"]["mass"]["sum"].T)


def test_many_numeric_edges_and_current_selection(particles):
    edges = np.arange(200, dtype=float)
    node = ChunkedProfile({"rxy": SimArray(edges, "kpc")}, chunk_size=1)
    data = CalculatorBase.from_key(node.signature_key)(particles[[4, 3, 3, 1]])
    assert data["count"].sum() == 4
    assert data["count"][1] == 3


@pytest.mark.parametrize("chunk_size", [1, 2, 9, 41, 2000])
@pytest.mark.parametrize("reverse", [True, False])
def test_one_pass_large_offset_small_dispersion(chunk_size, reverse):
    rng = np.random.default_rng(4)
    n = 513
    values = rng.integers(-10, 10, n)
    weight = rng.uniform(0.5, 8, n)
    columns = {"x": np.zeros(n), "v": values + 1e14, "w": weight}
    if reverse:
        columns = {name: col[::-1] for name, col in columns.items()}
    blocks = iter_particle_chunks(columns, columns.keys(), chunk_size=chunk_size)
    stats = chunked_profile(blocks, {"x": [0, 1]}, ("v",), weight_field="w")["fields"]["v"]
    ref = np.average((values - np.average(values, weights=weight)) ** 2, weights=weight)
    np.testing.assert_allclose(stats["variance"], ref, rtol=1e-13)
    assert next(blocks, None) is None


@pytest.mark.parametrize("size", [1, 2, 3, 4])
@pytest.mark.parametrize("reverse", [True, False])
def test_tiny_weight_outlier_does_not_set_reference(size, reverse):
    data = {"x": np.zeros(4), "v": np.array([1.0, 2.0, 3.0, 1e16]), "w": np.array([1.0, 1.0, 1.0, 1e-34])}
    if reverse:
        data = {k: v[::-1] for k, v in data.items()}
    blocks = iter_particle_chunks(data, data.keys(), chunk_size=size)
    stats = chunked_profile(blocks, {"x": [0, 1]}, ["v"], weight_field="w")["fields"]["v"]
    np.testing.assert_allclose(stats["mean"], 2, rtol=1e-13)
    np.testing.assert_allclose(stats["variance"], 0.67, rtol=1e-13)
    with pytest.raises(ValueError):
        chunked_profile([{"x": [0.0], "v": np.empty((1, 0))}], {"x": [0, 1]}, ["v"])


def test_unweighted_means_edge_ties_empty_and_unit_conversion():
    parts = [
        {"x": SimArray([], "kpc"), "m": SimArray([], "Msol")},
        {"x": SimArray([0.0, 0.5, 1], "kpc"), "m": SimArray([1.0, 2, 3], "Msol")},
        {"x": SimArray([1000, 2000], "pc"), "m": SimArray([4.0, 5], "Msol").in_units("kg")},
    ]
    data = chunked_profile(iter(parts), {"x": [-1, 0, 1, 2]}, ["m"])
    np.testing.assert_array_equal(data["count"], [0, 2, 3])
    np.testing.assert_allclose(data["fields"]["m"]["mean"], [np.nan, 1.5, 4])
    np.testing.assert_allclose(data["fields"]["m"]["variance"], [np.nan, 0.25, 2 / 3])
    np.testing.assert_allclose(data["fields"]["m"]["sum"], [0, 3, 12])
    np.testing.assert_allclose(data["weight"], [0, 2, 3])
    empty = chunked_profile([parts[0]], {"x": [0, 1]}, ["m"])
    assert empty["count"][0] == 0 and np.isnan(empty["fields"]["m"]["mean"][0])


def test_hdf5_shards_request_only_selected_fields_and_slice_component(tmp_path, monkeypatch):
    parts = [tmp_path / f"part{i}.h5" for i in range(2)]
    for i, path in enumerate(parts):
        with h5py.File(path, "w") as file:
            x = np.arange(i * 5, i * 5 + 5)
            file["PartType0/Coordinates"] = np.column_stack([x * 0, x, x * 0])
            file["PartType0/Masses"] = x + 1
            file["unused"] = x
    reads = []
    get = h5py.Dataset.__getitem__

    def tracked(ds, index):
        reads.append((ds.name, index))
        return get(ds, index)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", tracked)
    fields = {"y": ("PartType0/Coordinates", 1), "mass": "PartType0/Masses"}
    blocks = iter_hdf5_particles(
        iter(parts),
        fields,
        field_units={"y": "kpc a h^-1", "mass": "1e10 Msol h^-1"},
        chunk_size=2,
        conversion_context={"a": 0.25, "h": 0.5},
    )
    assert not reads
    data = chunked_profile(blocks, {"y": SimArray([0.0, 2.5, 5], "kpc")}, ["mass"])
    assert len(reads) == 12
    for name, selection in reads:
        index = selection
        if name.endswith("Coordinates"):
            index, component = selection
            assert component == 1
        assert name.startswith("/PartType0/")
        assert isinstance(index, slice) and index.stop - index.start <= 2
    np.testing.assert_array_equal(data["count"], [5, 5])
    np.testing.assert_allclose(data["fields"]["mass"]["sum"].in_units("Msol"), [30e10, 80e10])


@pytest.mark.parametrize("size", [0, -1, False, 1.5])
def test_invalid_chunk_size(size):
    with pytest.raises(ValueError):
        list(iter_particle_chunks({"x": [1]}, ["x"], chunk_size=size))


def test_reject_dynamic_or_malformed_streams():
    data = {"x": [1.0, 2.0], "m": [1.0, 3.0]}
    for axes in ({}, {"x": [1]}, {"x": [1, 1]}, {"x": [0, np.nan, 1]}):
        with pytest.raises(ValueError):
            chunked_profile([data], axes)
    for bad in ([1], [1, -1], [1, np.nan], np.ma.array([1.0, 2.0], mask=[1, 0])):
        with pytest.raises(ValueError):
            chunked_profile([{"x": [1.0, 2.0], "m": bad}], {"x": [0, 3]}, weight_field="m")
    with pytest.raises(ValueError):
        chunked_profile([data, {"x": [1.0, 2.0], "m": np.ones((2, 2))}], {"x": [0, 3]}, ["m"])
    with pytest.raises(units.UnitsException):
        chunked_profile([data, {"x": SimArray([1, 2], "kpc")}], {"x": [0, 3]})
    with pytest.raises(ValueError):
        chunked_profile([], {"x": [0, 3]})


@pytest.mark.data
def test_disk_profile_recovers_full_snapshot_statistics(_test_data):
    # Preserve native lengths and masses as code numbers. This test compares
    # the same raw rows without imposing any physical conversion convention.
    path = _test_data / "arepo" / "cosmobox_015.hdf5"
    datasets = {"x": ("PartType0/Coordinates", 0), "m": "PartType0/Masses", "temp": "PartType0/GrackleTemperature"}
    chunks = iter_hdf5_particles(path, datasets, field_units={"x": "1", "m": "1", "temp": "K"}, chunk_size=2048)
    edges = np.linspace(0, 10, 33)
    result = chunked_profile(chunks, {"x": edges}, ["temp"], weight_field="m")
    with h5py.File(path, "r") as f:
        x = f["PartType0/Coordinates"][:, 0]
        mass = f["PartType0/Masses"][:]
        temp = f["PartType0/GrackleTemperature"][:]
    count = np.histogram(x, bins=edges)[0]
    assert count.sum() == len(x)
    np.testing.assert_array_equal(result["count"], count)
    stats = result["fields"]["temp"]
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        selected = (x >= lo) & (x < hi)
        mu = np.average(temp[selected], weights=mass[selected])
        variance = np.average((temp[selected] - mu) ** 2, weights=mass[selected])
        np.testing.assert_allclose(result["weight"][i], mass[selected].sum(), rtol=1e-12)
        np.testing.assert_allclose(stats["mean"][i], mu, rtol=1e-12)
        np.testing.assert_allclose(stats["variance"][i], variance, rtol=1e-12)
