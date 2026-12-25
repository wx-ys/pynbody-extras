"""A measured grid is portable without a SimSnap or a live query engine."""

import json

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.calculate.store.base import InMemoryResultStore, ValueCodec


def particles():
    sim = pynbody.new(dm=2, star=2)
    sim["pos"][:] = [[0.2, 0, 0], [1.2, 0, 0], [2.1, 0.7, 0], [3.5, 1.1, 0]]
    sim["pos"].units = "kpc"
    sim["mass"][:] = [2, 3, 5, 7]
    sim["mass"].units = "Msol"
    return sim


codec = ValueCodec(portable_only=True)


def roundtrip(value):
    data = json.dumps(codec.encode(value), allow_nan=False)
    assert "pickle" not in data
    return codec.decode(json.loads(data))


def test_saved_versions_own_only_the_measurements_present_at_save_time():
    sim = particles()
    calc = Bin1D("r", edges=[0, 2, 4])
    result = calc.run(sim)
    store = InMemoryResultStore(codec=codec)

    def save():
        return store.store(result, sim_signature=("sim", 42), calculator_signature=calc.to_signature())

    blank = save()
    mass = result.value["mass.sum"]
    first = save()
    density = result.value["density"]
    star_count = result.value.star["count"]
    second = save()
    mass[0] = -100
    assert store.fetch(blank).value.keys() == []
    earlier = store.fetch(first).value
    assert earlier.keys() == ["mass.sum"]
    with pytest.raises(KeyError, match="density"):
        earlier["density"]
    saved = store.fetch(second).value
    assert not hasattr(saved, "sim")
    assert saved.axes.r is saved["mass.sum"].bins.axes[0] is saved.subsets["star"].axes.r
    np.testing.assert_allclose(saved.centers, [1, 3])
    assert saved.axes.find({"r"}) is saved.axes[0]
    np.testing.assert_allclose(saved.edges.in_units("pc"), [0, 2000, 4000])
    np.testing.assert_allclose(saved.axes.r.centers.in_units("pc"), [1000, 3000])
    np.testing.assert_allclose(saved["mass.sum"], [5, 12])
    assert saved["mass.sum"].units == mass.units
    assert saved["density"] is saved["mass.density"] is saved["mass.sum.density"]
    np.testing.assert_allclose(saved["density"], density)
    assert saved["density"].units == density.units
    np.testing.assert_array_equal(saved.subsets["star"]["count"], star_count)
    assert codec.encode(saved) == codec.encode(roundtrip(saved))


def test_pipeline_roundtrip_can_redraw_a_non_square_map():
    import matplotlib.pyplot as plt

    calc = Bin1D("x", edges=[0, 2, 4]) @ Bin1D("y", edges=[0, 0.5, 1, 1.5])
    result = Pipeline({"map": calc.with_active(["count", "mass.sum"])}).run(particles())
    grid = roundtrip(result.value)["map"]
    assert grid.shape_bins == (2, 3)
    assert grid["count"].axis_aliases == ("x", "y")
    fig, ax = plt.subplots()
    try:
        for cmap in ("magma", "viridis"):
            image = grid.imshow("mass.sum", ax=ax, cmap=cmap)
            assert image.get_cmap().name == cmap
            np.testing.assert_array_equal(image.get_array(), [[5, 0], [0, 5], [0, 7]])
    finally:
        plt.close(fig)


def test_one_grid_for_derived_weighted_and_distinct_callable_results():
    bins = Bin1D("r", edges=[0, 2, 4])(particles())
    mean = bins["x.mean@mass"]
    bins.queries.apply(len, name="n")
    bins.queries.apply(lambda sim: len(sim) + 1, name="n")
    encoded = codec.encode(bins)
    assert len(encoded["axes"]) == 1
    saved = roundtrip(bins)
    np.testing.assert_allclose(saved["x.mean@mass"], mean)
    np.testing.assert_allclose(saved["n"], [2, 2])
    np.testing.assert_allclose(saved["n#2"], [3, 3])


def test_large_sparse_grid_is_compressed_losslessly_and_bad_data_fails():
    axis = np.linspace(0, 4, 129)
    bins = (Bin1D("x", edges=axis) @ Bin1D("y", edges=axis))(particles())
    count = bins["count"]
    payload = codec.encode(bins)
    assert len(json.dumps(payload)) < count.nbytes / 4
    restored = roundtrip(bins)["count"]
    np.testing.assert_array_equal(restored, count)
    assert restored.dtype == count.dtype
    array = payload["fields"]["count"]["data"]
    array["shape"] = [1]
    with pytest.raises(ValueError, match="size"):
        codec.decode(payload)


def test_study_copy_detaches_live_grid_in_nested_outputs():
    from pynbodyext.calculate.study.table import StudyCell

    bins = Bin1D("r", edges=[0, 2, 4]).with_active(["mass.sum"])(particles())
    cell = StudyCell("succeeded", {"profile": bins})
    bins["count"]
    saved = cell.value["profile"]
    assert not hasattr(saved, "sim")
    saved["mass.sum"][0] = -100
    fresh = cell.value["profile"]
    assert fresh.keys() == ["mass.sum"]
    np.testing.assert_allclose(fresh["mass.sum"], [5, 12])
    assert fresh["mass.sum"].bins is fresh


def test_saved_derived_vector_and_gapped_bins():
    @Bin1D.derived("multi_index_for_archive", overwrite=True)
    def multi_index(model):
        return np.column_stack(np.unravel_index(np.arange(model.nbins), model.shape_bins))

    calc = Bin1D("x", lows=[0, 2], highs=[1, 3]) @ Bin1D("y", edges=[0, 0.5, 1, 1.5])
    bins = calc(particles())
    indices = bins["multi_index_for_archive"]
    saved = roundtrip(bins)
    assert not saved.axes.x.is_continuous
    np.testing.assert_array_equal(saved.axes.x.edges, [[0, 1], [2, 3]])
    np.testing.assert_array_equal(saved["multi_index_for_archive"], indices)


def test_single_active_string_is_one_query():
    axis = Bin1D("r", edges=[0, 2, 4])
    assert axis.with_active("count").signature_key == axis.with_active(["count"]).signature_key


def test_summary_and_archived_values_skip_live_query_engines():
    import subprocess
    import sys

    code = """
import sys
from types import SimpleNamespace

class Blocked:
    def find_spec(self, name, *args):
        if name in ('pynbodyext.calculate.bins._query_engines', 'pynbodyext.calculate.bins._query_cache'):
            raise ImportError(name)

sys.meta_path.insert(0, Blocked())
from pynbodyext.database.database import _record_summary, ValueCodec
_record_summary({}, SimpleNamespace(value={'__kind':'int','value':1}, created_at='today', pretty_key='x'), ValueCodec())
assert 'pynbodyext.calculate.bins.archive' not in sys.modules
from pynbodyext.calculate.bins.archive import SavedBins
"""
    result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_pinned_record_summary_needs_no_arrays_or_constructors(monkeypatch):
    import sqlite3

    from pynbodyext.calculate.store.base import ResultRecord

    axis = Bin1D("r", edges=[0, 2, 4]).with_active("mass.sum")
    calc = Pipeline({"profile": axis})
    result = calc.run(particles())
    result.value["profile"].star["count"]
    record = ResultRecord.from_result(
        result, sim_signature=("sim", 42), calculator_signature=calc.to_signature(), codec=codec
    )
    with sqlite3.connect(":memory:") as connection:
        (text,) = connection.execute("SELECT ?", (record.to_json(),)).fetchone()
    stored = ResultRecord.from_json(text)
    assert stored.ref == record.ref
    assert text.count('"bins_v1"') == 1
    assert stored.to_result(codec, rebuild_calculator=False).value["profile"].keys() == ["mass.sum"]
    monkeypatch.setattr(ValueCodec, "decode", lambda *args: pytest.fail("decoded payload"))
    (summary,) = codec.bin_summaries(stored.value)
    assert summary["output"] == ["profile"]
    assert summary["axes"] == [{"alias": "r", "bins": 2, "units": "kpc"}]
    assert summary["fields"] == {"mass.sum": "Msol"}
    assert summary["subsets"] == {"star": {"count": None}}
    assert "data_b64" not in json.dumps(summary)


@pytest.mark.parametrize("nested_first", [True, False])
def test_family_cache_and_saved_values_respect_the_parent_selection(nested_first):
    from pynbodyext.filters import Sphere

    bins = Bin1D("r", edges=[0, 2, 4])(particles())
    inner = bins[Sphere("3 kpc")]
    if nested_first:
        inner.star["count"]
    np.testing.assert_array_equal(bins.star["count"], [0, 2])
    np.testing.assert_array_equal(inner.star["count"], [0, 1])
    assert inner.star is inner[pynbody.family.star]
    saved = roundtrip(bins)
    np.testing.assert_array_equal(saved.subsets["star"]["count"], [0, 2])
    (nested,) = (name for name in saved.subsets if name.endswith("/star"))
    assert "Sphere" in nested
    np.testing.assert_array_equal(saved.subsets[nested]["count"], [0, 1])


def test_equivalent_filters_share_one_particle_cache():
    from pynbodyext.filters import Sphere

    bins = Bin1D("r", edges=[0, 2, 4])(particles())
    assert bins[Sphere(3)] is bins[Sphere(3.0)]


def test_smoothed_and_strict_maps_are_distinct_on_one_grid():
    sim = particles()
    sim["smooth"] = pynbody.array.SimArray(np.full(4, 0.25), "kpc")
    edges = np.linspace(0, 4, 9)
    bins = (Bin1D("x", edges=edges) @ Bin1D("y", edges=edges))(sim)
    strict = bins["mass.sum"]
    smoothed = bins.sph_render["mass.sum"]
    saved = roundtrip(bins)
    (rendered,) = saved.subsets.values()
    assert rendered.axes is saved.axes
    np.testing.assert_allclose(saved["mass.sum"], strict)
    np.testing.assert_allclose(rendered["mass.sum"], smoothed)


def test_compression_keeps_noise_raw_and_refuses_trailing_streams():
    import base64
    import zlib

    compressed = ValueCodec(portable_only=True, compress_arrays=True)
    noise = np.random.default_rng(0).normal(size=(128, 128))
    assert compressed.encode(noise) == codec.encode(noise)
    data = compressed.encode(np.zeros_like(noise))
    assert data["__kind"] == "array_zlib_v1"
    data["data_b64"] = base64.b64encode(base64.b64decode(data["data_b64"]) + zlib.compress(b"x")).decode()
    with pytest.raises(ValueError, match="trailing"):
        compressed.decode(data)


def test_full_pipeline_debug_record_keeps_one_grid_and_its_named_view():
    from pynbodyext.calculate.result.enums import RecordPolicy
    from pynbodyext.calculate.store.base import ResultRecord

    calc = Pipeline({"profile": Bin1D("r", edges=[0, 2, 4]).with_active("mass.sum")})
    result = calc.run(particles(), default_record_policy=RecordPolicy.FULL)
    record = ResultRecord.from_result(
        result, sim_signature=("sim", 42), calculator_signature=calc.to_signature(), codec=codec
    )
    text = record.to_json()
    assert text.count('"bins_v1"') == 1
    restored = ResultRecord.from_json(text).to_result(codec)
    assert restored.named["profile"].record.value is restored.value["profile"]
