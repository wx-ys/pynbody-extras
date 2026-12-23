"""Verify versioned visual products, optional SQL and explicit file reads."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate import Bin1D, Bin3D, InMemoryResultStore, RecordRef, VolumeData, VoronoiData
from pynbodyext.calculate.store import ExternalFileRef, ValueCodec
from pynbodyext.plot.image import ImageData
from pynbodyext.imaging.volume import Camera, CameraPath, EvolutionFrame, MultibandImage, TransferFunction
from pynbodyext.properties import VoronoiMeasurement, read_fields


def test_public_viz_does_not_import_database_or_pyplot():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['sqlalchemy'] = None
from pynbodyext import viz
assert 'pynbodyext.database' not in sys.modules and 'matplotlib.pyplot' not in sys.modules
assert viz.Camera and viz.view and viz.scene and viz.grid and viz.HDF5Storage
""",
        ],
        check=True,
    )


def grid():
    return VolumeData(
        axes=("z", "x", "y"),
        periodic=True,
        include_rightmost=(True, False, True),
        edges=tuple(SimArray(np.arange(n + 1), "kpc") for n in (3, 4, 2)),
        rho=SimArray(np.arange(24, dtype=np.float32).reshape(3, 4, 2), "Msol kpc^-3"),
        temp=SimArray(np.ones((3, 4, 2)) * 10, "K"),
    )


def test_grid_is_interoperable_and_partial_read_preserves_geometry(tmp_path):
    storage = viz.HDF5Storage(tmp_path, threshold_bytes=0)
    volume = grid()
    assert storage.encode(volume)["__kind"] == "measurement_v1"
    assert not list(tmp_path.iterdir())
    ref = storage.write(volume)
    assert isinstance(ref, ExternalFileRef) and ref.inspect(True).checksum_verified
    np.testing.assert_array_equal(read_fields(ref.uri)["rho"], volume["rho"])
    recovered = storage.read(ref)
    assert type(recovered) is VolumeData and set(recovered) == set(volume)
    assert recovered.periodic and recovered["rho"].dtype == volume["rho"].dtype
    crop = storage.read(ref, fields=["rho"], region=(slice(1, None), slice(0, 2), slice(0, 1)))
    assert crop.axes == volume.axes and not crop.periodic
    assert crop.include_rightmost == (True, False, False) and "temp" not in crop
    np.testing.assert_array_equal(crop.edges[0], [1, 2, 3])
    np.testing.assert_array_equal(crop["rho"], volume["rho"][1:, :2, :1])
    assert crop["rho"].units.ratio("Msol kpc^-3") == pytest.approx(1)
    with pytest.raises(ValueError):
        storage.read(ref, fields=["axis0_edges"])


def test_file_scope_integrity_and_store_versions(tmp_path):
    storage = viz.HDF5Storage(tmp_path / "arrays", threshold_bytes=0)
    bare = np.arange(120, dtype=">i4").reshape(4, 6, 5)[:, ::-1, :]
    ref = storage.write(bare)
    region = (slice(1, 3), slice(None), slice(2, 4))
    np.testing.assert_array_equal(storage.read(ref, region=region), bare[region])
    with pytest.raises(ValueError, match="directory"):
        viz.HDF5Storage(tmp_path / "other").read(ref)
    with pytest.raises(ValueError, match="HDF5Storage"):
        ValueCodec().decode(storage.encode_result(bare))
    path = Path(ref.uri)
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="changed"):
        storage.read(ref)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        storage.read(ref)
    with pytest.raises(ValueError):
        viz.HDF5Storage(tmp_path, threshold_bytes=-1)


def test_nested_products_only_write_on_save(tmp_path):
    storage = viz.HDF5Storage(tmp_path, threshold_bytes=0, portable_only=True)
    inputs = {"grid": grid(), "maps": {"array": np.arange(10.0)}}
    assert storage.content_hash(inputs) == ValueCodec().content_hash(inputs)
    assert not list(tmp_path.iterdir())
    saved = storage.encode_result(inputs)
    assert len(list(tmp_path.glob("*.h5"))) == 2
    assert "data_b64" not in json.dumps(saved)
    restored = storage.decode(saved)
    np.testing.assert_array_equal(restored["maps"]["array"], inputs["maps"]["array"])
    np.testing.assert_array_equal(restored["grid"]["rho"], inputs["grid"]["rho"])


@pytest.mark.parametrize("external", [False, True])
def test_load_discovery_hit_selects_pinned_output(tmp_path, external):
    from test_database import write_snapshot

    from pynbodyext import Database
    from pynbodyext.calculate import Pipeline

    sim = write_snapshot(tmp_path / "particles")
    cube = Bin3D(*(Bin1D(k, 0, 12, 4) for k in "xyz"))
    volume = viz.grid(cube, key="mass.sum.density")
    plan = Pipeline({"nested": Pipeline({"density": volume}), "plane": volume.slice("x", 2)})
    storage = viz.HDF5Storage(tmp_path / "products", threshold_bytes=0) if external else None
    with Database(tmp_path / "catalog.sqlite", codec=storage) as db:
        original = plan.run(sim)
        original.save(db)
        hit = db.volumes.filter(field="values").one()
        expected = original.value["nested"]["density"]["values"]
        assert hit.output_path == ("nested", "density")
        if external:
            # Reading this leaf should never decode its sibling, or trust an edited hit.
            image = db.images.filter().one()
            Path(image.metadata["external"]["uri"]).unlink()
            hit.metadata["external"]["uri"] = "invalid"
            crop = viz.load(db, hit, region=(slice(0, 2), slice(None), slice(None)))
            np.testing.assert_array_equal(crop["values"], expected[:2])
        np.testing.assert_array_equal(viz.load(db, hit)["values"], expected)


def test_camera_transfer_frame_and_path_portable(tmp_path):
    codec = ValueCodec(portable_only=True)
    cam = Camera.perspective((1, 1, -1), (0, 0, 1), (34, 26), 3, (4, 3), near=0.2)
    tf = TransferFunction().constant(color="white", weight_field="rho", reference="20 Msol kpc^-3")
    frame = grid().render(cam, tf)
    evolved = EvolutionFrame(cam, frame.rgb, frame.transmittance, frame.coverage, SimArray(0.8, "Gyr"), (0, 1), 0.4)
    path = CameraPath.orbit(cam, 3)

    def restore(obj):
        return codec.decode(json.loads(json.dumps(codec.encode(obj))))

    assert restore(tf).to_dict() == tf.to_dict()
    assert restore(cam).to_dict() == cam.to_dict()
    np.testing.assert_array_equal(restore(path)[1].rays()[0], path[1].rays()[0])
    for original in (frame, evolved):
        copy = restore(original)
        assert type(copy) is type(original)
        np.testing.assert_array_equal(copy.rgb, original.rgb)
        np.testing.assert_array_equal(copy.transmittance, original.transmittance)
        np.testing.assert_array_equal(copy.coverage, original.coverage)
        np.testing.assert_array_equal(copy.camera.rays()[1], cam.rays()[1])
    assert not restore(evolved).is_snapshot and restore(evolved).time.units == evolved.time.units
    storage = viz.HDF5Storage(tmp_path)
    np.testing.assert_array_equal(storage.read(storage.write(frame)).rgb, frame.rgb)


def test_structured_products_and_masked_arrays(tmp_path):
    storage = viz.HDF5Storage(tmp_path, threshold_bytes=0)
    sites = VoronoiData.from_fields([[0, 0, 0], [0, 0, 1]], boxsize=4, rho=SimArray([1.0, 2.0], "Msol kpc^-3"))
    cam = Camera((0, 0, 0), (0, 0, 1), 1, 2, (4, 3))
    tf = TransferFunction().constant(color="white")
    observed = viz.view(cam).integral("rho", name="gas").render(tf).apply(sites)
    for obj in (sites, observed, observed.images["gas"], observed.bands):
        ref = storage.write(obj)
        result = storage.read(ref)
        assert type(result) is type(obj)
        if isinstance(result, VoronoiData):
            np.testing.assert_allclose(result.project(cam).data, obj.project(cam).data)
        elif isinstance(result, ImageData):
            np.testing.assert_array_equal(result.data, obj.data)
        elif isinstance(result, MultibandImage):
            np.testing.assert_array_equal(result.to_rgb(), obj.to_rgb())
        else:
            np.testing.assert_array_equal(result.images["gas"].data, obj.images["gas"].data)
            np.testing.assert_array_equal(result.to_frame().rgb, obj.to_frame().rgb)
    masked = np.ma.array(SimArray([1.0, 2.0, 3.0], "K"), mask=[True, False, False])
    for saved in (storage.read(storage.write(masked)), ValueCodec().decode(ValueCodec().encode(masked))):
        np.testing.assert_array_equal(saved.mask, masked.mask)
        assert saved.data.units == masked.data.units


def test_threshold_small_values_and_replay(tmp_path):
    from pynbodyext.calculate import CalculatorBase

    gas = pynbody.new(gas=2)
    gas["pos"] = SimArray([[0, 0, -0.5], [0, 0, 0.5]], "kpc")
    gas["rho"] = SimArray([1.0, 2.0], "Msol kpc^-3")
    store = InMemoryResultStore(codec=viz.HDF5Storage(tmp_path, threshold_bytes=0))
    plan = VoronoiMeasurement("rho")
    original = plan.run(gas, store=store)
    copy = store.fetch(original.store_ref)
    assert isinstance(copy.value, VoronoiData)
    assert CalculatorBase.from_key(copy.calculator.signature_key).signature_key == plan.signature_key
    assert len(list(tmp_path.glob("*.h5"))) == 1
    assert viz.HDF5Storage(tmp_path).encode_result(grid())["__kind"] == "measurement_v1"


@pytest.mark.parametrize("dtype, fill", [("uint8", None), ("int16", None), ("complex64", 1 + 3j)])
def test_masked_fill_and_region_roundtrip(tmp_path, dtype, fill):
    values = np.ma.array([1, 2, 3], dtype=dtype, mask=[True, False, True], hard_mask=True, fill_value=fill)
    store = viz.HDF5Storage(tmp_path, threshold_bytes=0, portable_only=True)
    inline = ValueCodec(portable_only=True)
    for copy in (inline.decode(inline.encode(values)), store.read(store.write(values), region=(slice(1, 3),))):
        assert copy.hardmask
        assert copy.fill_value == values.fill_value
        np.testing.assert_array_equal(copy.mask, values.mask[-len(copy) :])


@pytest.mark.data
def test_database_external_cache_and_reopen(tmp_path, _test_data):
    from pynbodyext import Database

    gas = pynbody.load(_test_data / "arepo" / "agora_100.hdf5").gas
    cube = Bin3D(*(Bin1D(k, "480 kpc", "520 kpc", n) for k, n in zip("xyz", (7, 6, 4), strict=True)))
    plan = cube[cube.queries.deposit("mass", method="cic").density].volume
    directory = tmp_path / "fields"
    database = tmp_path / "analysis.sqlite"
    codec = viz.HDF5Storage(directory, threshold_bytes=0)
    with Database(database, codec=codec) as db:
        first = plan.run(gas).save(db, name="density")
        hit = plan.run(gas, database=db)
        assert hit.from_store and isinstance(hit.value, VolumeData)
        second = plan.run(gas).save(db, name="density")
        one, two = (db.describe(r)["viz"]["external"]["uri"] for r in (first, second))
        assert one != two and first.version_id != second.version_id
        ref = RecordRef.from_json(first.to_json())
        expected = hit.value["values"]
    with Database(database, read_only=True) as db:
        assert db.describe(ref)["viz"]["storage"] == "hdf5"
        with pytest.raises(ValueError, match="HDF5Storage"):
            db.fetch(ref)
    with Database(database, codec=viz.HDF5Storage(directory), read_only=True) as db:
        db.bind_loader("default", lambda *_: pytest.fail("reopened snapshot"))
        np.testing.assert_array_equal(db.fetch(ref).value["values"], expected)
        cut = viz.load(db, ref, region=(slice(1, 4), slice(None), slice(0, 1)))
        np.testing.assert_array_equal(cut["values"], expected[1:4, :, :1])
        Path(two).unlink()
        assert db.describe(second)["viz"]["fields"]["values"]["shape"] == [7, 6, 4]
        with pytest.raises(FileNotFoundError):
            db.fetch(second)
        assert isinstance(viz.load(db, ref), VolumeData)
