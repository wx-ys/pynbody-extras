"""Stream shared mesh estimates directly to regular HDF5 field products."""

import hashlib
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
import pytest
from pynbody.array import SimArray
from test_viz_interpolation import integrated, volume

from pynbodyext import viz
from pynbodyext.calculate.store import ExternalFileRef
from pynbodyext.properties import read_fields
from pynbodyext.viz import grid_io


@pytest.mark.parametrize("method", ["dtfe", "natural_neighbor"])
@pytest.mark.parametrize("cache_weights", [True, False])
def test_chunked_grid_matches_separate_fields_on_shifted_periodic_box(tmp_path, method, cache_weights):
    source = volume()
    source["temp"][:] = np.arange(9) - 3.5
    edges = ([-0.4, 0.1, 0.8, 1.6], [0.2, 0.26, 0.6, 1.2], [0, 0.9, 3])
    path = tmp_path / "fields.h5"
    ref = viz.write_grid(
        path,
        source,
        method=method,
        fields={"temperature": "temp"},
        masses={"rho": "mass"},
        edges=edges,
        block_shape=(2, 1, 3),
        batch_size=2,
        cache_weights=cache_weights,
    )
    assert isinstance(ref, ExternalFileRef) and ref.inspect(True).checksum_verified
    assert Path(ref.uri) == path.absolute() and list(tmp_path.iterdir()) == [path]
    with h5py.File(path) as f:
        assert f.attrs["complete"]
        assert f["temperature"].chunks == f["rho"].chunks == (2, 1, 2)
    fields = read_fields(path)
    assert set(fields["fields"]) == {"temperature", "rho"}
    store = viz.HDF5Storage(tmp_path)
    full = store.read(ref)
    assert isinstance(full, viz.VolumeData) and full.periodic and full.axes == tuple("xyz")
    assert integrated(full, "rho") == pytest.approx(36, rel=2e-12)
    for key, inputs in (("temperature", {"field": "temp"}), ("rho", {"mass": "mass"})):
        expected = viz.resample(source, method=method, edges=edges, **inputs)["values"]
        assert full[key].units.ratio(expected.units) == pytest.approx(1)
        np.testing.assert_allclose(full[key], expected, rtol=2e-12, atol=1e-12)
        np.testing.assert_array_equal(full[key], fields[key])
    region = (slice(1, 3), slice(0, 2), slice(1, 2))
    crop = store.read(ref, fields=["rho"], region=region)
    assert "temperature" not in crop and not crop.periodic
    assert crop.include_rightmost == (True, False, True)
    np.testing.assert_array_equal(crop.edges[0], edges[0][1:])
    np.testing.assert_array_equal(crop["rho"], full["rho"][region])


def test_storage_writes_distinct_files_for_prepared_sampler_and_preserves_missing_values(tmp_path):
    sites = np.vstack([np.zeros(3), np.eye(3)])
    data = viz.VoronoiVolume(sites, temp=SimArray([1, 2, 4, 8], "K"))
    model = viz.interpolate(data, method="dtfe", field="temp")
    store = viz.HDF5Storage(tmp_path / "products")
    ref = store.write_grid(model, resolution=3, block_shape=(1, 2, 2), name="temp")
    again = store.write_grid(model, resolution=1)
    assert ref.uri != again.uri
    grid = store.read(ref)
    assert not grid.periodic and np.isnan(grid["temp"][-1, -1, -1])
    np.testing.assert_allclose(grid["temp"], viz.resample(model, resolution=3)["values"])
    assert "values" in store.read(again)


def test_write_grid_writes_each_block_before_requesting_the_next(tmp_path, monkeypatch):
    model = viz.interpolate(volume(), method="dtfe", fields=["temp"])
    cls = type(model.grid(resolution=3))
    blocks = cls.blocks
    write = h5py.Dataset.__setitem__
    writes = []

    def record(dataset, region, data):
        if dataset.name == "/temp":
            writes.append(region)
        return write(dataset, region, data)

    def check(self, **kwargs):
        for region, values in blocks(self, **kwargs):
            assert not writes
            yield region, values
            assert writes.pop() == region

    monkeypatch.setattr(h5py.Dataset, "__setitem__", record)
    monkeypatch.setattr(cls, "blocks", check)
    ref = viz.write_grid(tmp_path / "stream.h5", model, resolution=3, block_shape=(2, 2, 2))
    np.testing.assert_allclose(read_fields(ref.uri)["temp"], 40)


def test_write_grid_refuses_overwrite_and_unmeasured_recipes(tmp_path):
    path = tmp_path / "grid.h5"
    path.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        viz.write_grid(path, volume(), method="dtfe", mass="mass", resolution=1)
    assert path.read_bytes() == b"keep"
    with pytest.raises(TypeError):
        viz.write_grid(tmp_path / "recipe.h5", viz.VoronoiMeasurement("mass"), method="dtfe", mass="mass", resolution=1)
    assert list(tmp_path.iterdir()) == [path]


def test_publication_does_not_replace_file_created_during_sampling(tmp_path, monkeypatch):
    path = tmp_path / "out.h5"
    digest = hashlib.file_digest

    def competing_writer(handle, algorithm):
        path.write_bytes(b"other writer")
        return digest(handle, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", competing_writer)
    with pytest.raises(FileExistsError):
        viz.write_grid(path, volume(), method="dtfe", mass="mass", resolution=1)
    assert path.read_bytes() == b"other writer"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "bad",
    [
        {"block_shape": (1, 2)},
        {"block_shape": (0, 1, 2)},
        {"block_shape": (2, 1, True)},
        {"batch_size": -1},
        {"cache_weights": 1},
        {"name": "axis1_edges"},
        {"name": "fields"},
        {"name": "product_field"},
    ],
)
def test_write_grid_rejects_invalid_settings_without_files(tmp_path, bad):
    with pytest.raises((ValueError, TypeError)):
        viz.write_grid(tmp_path / "grid.h5", volume(), method="dtfe", mass="mass", resolution=2, **bad)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("cache_weights", [True, False])
def test_grid_failure_closes_weight_cache_and_leaves_no_partial_product(tmp_path, monkeypatch, cache_weights):
    path = tmp_path / "out.h5"
    handles = []
    model = viz.interpolate(volume(), method="dtfe", masses={"rho": "mass"})
    cls = type(model.grid(resolution=4))
    original = cls.blocks

    def failing_blocks(self, *, scratch, **options):
        assert options["cache_bytes"] == 0
        assert (scratch is not None) == cache_weights
        if scratch is not None:
            assert not scratch.read()
            handles.append(scratch)
        yield from original(self, scratch=scratch, **options)
        if scratch is not None:
            assert scratch.seek(0, 2) > 0
        assert not path.exists()
        raise OSError("Late failure")

    monkeypatch.setattr(cls, "blocks", failing_blocks)
    with pytest.raises(OSError, match="Late failure"):
        viz.write_grid(path, model, resolution=4, block_shape=(2, 2, 2), cache_weights=cache_weights)
    assert all(handle.closed for handle in handles)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("operation", ["read", "write"])
def test_short_scratch_io_never_publishes_grid(tmp_path, monkeypatch, operation):
    class ShortStream(BytesIO):
        def write(self, data):
            return super().write(data[:-1] if operation == "write" else data)

        def read(self, size=-1):
            data = super().read(size)
            return data[:-1] if operation == "read" else data

    scratch = ShortStream()
    monkeypatch.setattr(grid_io, "TemporaryFile", lambda **options: scratch)
    with pytest.raises(OSError, match="Truncated" if operation == "read" else "Short write"):
        viz.write_grid(tmp_path / "out.h5", volume(), method="dtfe", mass="mass", resolution=3)
    assert scratch.closed and not list(tmp_path.iterdir())


def test_grid_writer_delegates_the_field_format_to_products():
    from import_graph import runtime_imports

    imports = runtime_imports(Path(grid_io.__file__), grid_io.__package__)
    assert {name for name in imports if name.startswith(("pynbodyext.properties","pynbodyext.products"))} == {
        "pynbodyext.products._field_blocks"
    }


@pytest.mark.parametrize("fault", ["missing", "extra", "region", "fields", "shape"])
def test_invalid_field_stream_never_marks_a_product_complete(tmp_path, fault):
    from pynbodyext.products._field_blocks import write_field_blocks

    def blocks(size):
        assert size == (1, 2, 1)
        region = (slice(0, 1), slice(0, 2), slice(0, 1))
        values = {"temp": np.ones(size)}
        if fault == "missing":
            return
        if fault == "region":
            region = (slice(1, 2), *region[1:])
        elif fault == "fields":
            values = {"rho": np.ones(size)}
        elif fault == "shape":
            values = {"temp": np.ones((1, 1, 1))}
        yield region, values
        if fault == "extra":
            yield region, values

    with h5py.File(tmp_path / "unfinished.h5", "x") as file:
        with pytest.raises(ValueError):
            write_field_blocks(
                file,
                edges=([0, 1], [0, 1, 2], [0, 1]),
                periodic=False,
                units={"temp": SimArray([1], "K").units},
                block_shape=(2, 2, 2),
                blocks=blocks,
            )
        assert not file.attrs["complete"]
