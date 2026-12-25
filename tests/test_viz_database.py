"""Metadata discovery over confirmed visualization results uses no scientific payloads."""

import subprocess
import sys
from dataclasses import dataclass

import numpy as np
import pytest
from pynbody.array import SimArray
from sqlalchemy import event
from test_database import write_snapshot

from pynbodyext import Database, viz
from pynbodyext.calculate import Bin1D, Bin2D, Bin3D, Pipeline, Post, VoronoiData
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.database import DatabasePersistenceError
from pynbodyext.imaging.volume import MultibandImage, TransferFunction
from pynbodyext.properties import Camera


def plans(method="cic"):
    x, y, z = (Bin1D(axis, 0, 12, count) for axis, count in zip("xyz", (3, 2, 4), strict=True))
    cube = Bin3D(z, x, y)
    return cube[cube.queries.deposit("mass", method=method).density].volume, Bin2D(x, y)["mass.sum"].image


@dataclass(frozen=True)
class Bands(Post, name="test_viz_database_bands"):
    def process(self, image):
        return MultibandImage({"i": image, "r": image, "g": image})


@dataclass(frozen=True)
class Sites(Post, name="test_viz_database_sites"):
    def process(self, volume):
        return VoronoiData.from_fields([[0, 0, 0], [1, 0, 0]], rho=[1.0, 2.0], boxsize=2)


@dataclass(frozen=True)
class Values(Post, name="test_viz_database_values"):
    def process(self, volume):
        values = volume["values"]
        return np.ma.array(values, mask=values == 0)


@dataclass(frozen=True)
class Frame(Post, name="test_viz_database_frame"):
    def process(self, observation):
        return observation.to_frame()


@dataclass(frozen=True)
class Evolve(Post, name="test_viz_database_evolve"):
    blend: bool

    def process(self, frame):
        return viz.EvolutionFrame(
            frame.camera,
            frame.rgb,
            frame.transmittance,
            frame.coverage,
            SimArray(800.0, "Myr"),
            (2, 3) if self.blend else (2, 2),
            0.4 if self.blend else 0.0,
        )


@pytest.mark.parametrize(("storage", "blend"), [("inline", False), ("hdf5", True)])
def test_evolution_images_keep_frame_time_and_source_indices(tmp_path, storage, blend):
    sim = write_snapshot(tmp_path / "particles")
    camera = Camera((6, 6, 6), (0, 0, 1), (12, 12), 12, (3, 2))
    render = viz.view(camera).render(TransferFunction().constant(color="white"))(plans()[0])
    plan = Evolve(blend)(Frame()(render))
    path = tmp_path / "frames.sqlite"
    codec = viz.HDF5Storage(tmp_path, threshold_bytes=0) if storage == "hdf5" else None
    with Database(path, codec=codec) as db:
        ref = plan.run(sim).save(db)
    with Database(path, read_only=True) as db:
        hit = db.images.filter(band="R", storage=storage).one()
        assert hit.ref.record_ref == ref
        assert hit.metadata == db.describe(ref)["viz"]
        assert hit.metadata["time_gyr"] == pytest.approx(0.8)
        assert hit.metadata["source_indices"] == ([2, 3] if blend else [2, 2])
        assert hit.metadata["fraction"] == (0.4 if blend else 0.0)
        assert hit.metadata["is_snapshot"] is (not blend)
    with Database(path, read_only=True, codec=codec) as db:
        assert isinstance(db.fetch(hit.ref).value, viz.EvolutionFrame)


def test_external_array_metadata_without_changing_inline_descriptions(tmp_path):
    sim = write_snapshot(tmp_path / "particles")
    plan = Values()(plans()[0])
    measured = plan.run(sim)
    storage = viz.HDF5Storage(tmp_path, threshold_bytes=0)
    with Database(tmp_path / "external.sqlite", codec=storage) as db:
        ref = measured.save(db)
        desc = db.describe(ref)["viz"]
        assert desc["kind"] == "array"
        assert desc["storage"] == "hdf5"
        assert desc["external"]["uri"].endswith(".h5")
        assert desc["shape"] == [4, 3, 2]
        assert desc["units"] == "Msol kpc**-3"
        assert desc["masked"] is True
        assert not db.volumes.filter()
        cut = viz.load(db, ref, region=(slice(1, 3), slice(None), slice(None)))
        np.testing.assert_array_equal(cut.mask, measured.value.mask[1:3])
        np.testing.assert_array_equal(cut.data, measured.value.data[1:3])
        assert cut.data.units == measured.value.data.units
    with Database(tmp_path / "inline.sqlite") as db:
        assert "viz" not in db.describe(plan.run(sim).save(db))


def test_named_observation_metadata(tmp_path):
    sim = write_snapshot(tmp_path / "particles")
    camera = Camera((6, 6, 6), (0, 0, 1), (12, 12), 12, (3, 2))
    request = viz.view(camera).integral(name="column").render(TransferFunction().constant(color="white"))
    plan = request(plans()[0])
    with Database(tmp_path / "observations.sqlite") as db:
        receipt = plan.run(sim).save(db)
        hit = db.observations.filter(method="cic", field="column").one()
        assert hit.ref.record_ref == receipt
        assert hit.metadata["camera"]["resolution"] == [3, 2]
        assert hit.metadata["shape"] == [2, 3]
        assert hit.metadata["projections"] == [["column", "integral", "values", None]]
        assert hit.metadata["fields"]["column"]["units"] == str(db.fetch(hit.ref).value.images["column"].units)
        assert hit.metadata["transfer"]["layers"][0]["kind"] == "constant"
        assert hit.metadata["band_fields"]["R"]["shape"] == [2, 3]
        assert db.observations.filter(band="R").one() == hit
        frame = Frame()(plan).run(sim).save(db)
        raster = db.images.filter(band="R").one()
        assert raster.ref.record_ref == frame
        assert raster.metadata["transmittance"]["shape"] == [2, 3]
        assert raster.metadata["coverage"]["shape"] == [2, 3]
        assert raster.metadata["camera"] == hit.metadata["camera"]


def test_codec_and_volume_fields_saved_and_read_without_particle_or_array_io(tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "snapshot_099")
    source, xy = plans()
    db_path = tmp_path / "results.sqlite"
    codec = ValueCodec(portable_only=True)
    with Database(db_path, codec=codec) as db:
        assert db.codec is codec
        ref = source.run(sim).save(db)
        im_ref = xy.run(sim).save(db)
        bands_ref = Bands()(xy).run(sim).save(db)
        mesh_ref = Sites()(source).run(sim).save(db)

    def forbid(*args, **kwargs):
        pytest.fail("metadata browsing attempted a load")

    with Database(db_path, read_only=True) as db:
        sql = []
        event.listen(db._engine, "before_cursor_execute", lambda conn, cur, stmt, *_: sql.append(stmt))
        db.bind_loader("default", forbid)
        monkeypatch.setattr(ValueCodec, "decode", forbid)
        meta = db.describe(ref)
        assert meta["shape"] == [4, 3, 2]
        assert meta["units"] == "Msol kpc**-3"
        volume = meta["viz"]
        assert volume["kind"] == "volume" and volume["method"] == "cic"
        assert volume["axes"] == ["z", "x", "y"]
        assert volume["fields"]["values"]["units"] == meta["units"]
        assert volume["fields"]["values"]["shape"] == meta["shape"]
        assert volume["periodic"] is False
        volumes = db.volumes.filter(field="values", method="cic", snapshot="snapshot_099", storage="inline")
        assert volumes.one().ref.record_ref == ref
        assert volumes.one().metadata == volume
        assert not db.volumes.filter(field="foo")
        assert not db.volumes.filter(storage="hdf5")
        assert db.volumes.filter(method="voronoi", field="rho").one().ref.record_ref == mesh_ref
        mesh = db.describe(mesh_ref)["viz"]
        assert mesh["sites"]["shape"] == [2, 3] and mesh["periodic"] is True
        assert db.describe(im_ref)["viz"]["shape"] == [2, 3]
        assert db.describe(bands_ref)["viz"]["bands"] == ["i", "r", "g"]
        assert db.images.filter(band="r").one().ref.record_ref == bands_ref
        assert not db.observations.filter()
        assert all("record_json" not in query for query in sql)


def test_source_producer_describes_method_without_a_database_allowlist(tmp_path, monkeypatch):
    from pynbodyext.calculate.bins.nodes import FieldJob

    source, _ = plans("ngp")
    monkeypatch.setattr(FieldJob, "_source_method", staticmethod(lambda init: "custom"), raising=False)
    sim = write_snapshot(tmp_path / "particles")
    with Database(tmp_path / "db") as db:
        ref = source.run(sim).save(db)
        assert db.describe(ref)["viz"]["method"] == "custom"


@pytest.mark.parametrize("nested", [False, True])
def test_cold_fetch_and_resave_preserves_each_pinned_method(tmp_path, nested):
    sim = write_snapshot(tmp_path / "particles")
    source, _ = plans("ngp")
    if nested:
        other, _ = plans()
        source = Pipeline({"first": source, "maps": Pipeline({"second": other})})
    path = tmp_path / "results.sqlite"
    with Database(path) as db:
        source.run(sim).save(db)
    code = """
import sys
from pynbodyext import Database

with Database(sys.argv[1]) as db:
    hit = db.volumes.filter(method="ngp").one()
    before = db.describe(hit.ref)
    loaded = db.fetch(hit.ref)
    assert "pynbodyext.extensions.bin_derived.deposition" not in sys.modules
    new = loaded.save(db)
    assert new.version_id != hit.ref.record_ref.version_id
    assert new.cache_key == hit.ref.record_ref.cache_key
    after = db.describe(new)
    key = "viz_outputs" if hit.output_path else "viz"
    assert after[key] == before[key], (after[key], before[key])
    assert db.volumes.filter(method="ngp").one().ref.record_ref == new
    if hit.output_path:
        assert db.volumes.filter(method="cic").one().output_path == ("maps", "second")
    assert "pynbodyext.extensions.bin_derived.deposition" not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-B", "-c", code, str(path)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_fetch_rejects_method_metadata_for_another_receipt(tmp_path):
    from pynbodyext.database.models import ResultSummary

    sim = write_snapshot(tmp_path / "particles")
    with Database(tmp_path / "db") as db:
        source, _ = plans("ngp")
        first = source.run(sim).save(db)
        hit = db.volumes.filter(method="ngp").one()
        second = source.run(sim).save(db)
        with db._repo.session() as session, session.begin():
            session.get(ResultSummary, first.version_id).ref_json = second.to_json()
        with pytest.raises(ValueError, match="summary conflicts with its receipt"):
            db.fetch(hit.ref)


def test_pending_private_pinned_version_recovery_and_snapshot_scope(tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "particles")
    source, _ = plans("ngp")
    path = tmp_path / "results.sqlite"
    with Database(path) as db, Database(tmp_path / "other.sqlite") as other:
        snap = db.register(sim, simulation="run", snapshot="99")
        other_snap = other.register(sim, simulation="run", snapshot="99")
        first = source.run(snap).store_ref
        hit = db.volumes.filter(snapshot=99, method="ngp", objects=snap).one()
        assert hit.ref.record_ref == first
        with pytest.raises(ValueError, match="another database"):
            db.volumes.filter(objects=other_snap)
        with pytest.raises(ValueError, match="another database"):
            other.fetch(hit.ref)
        with monkeypatch.context() as m:

            def interrupted(*args):
                raise RuntimeError("pause")

            m.setattr(db, "_finish_save", interrupted)
            with pytest.raises(DatabasePersistenceError) as failure:
                source.run(snap, mode="refresh")
        assert not db.volumes.filter()
        receipt = failure.value.result_ref
        db.recover(receipt)
        db.recover(receipt)
        refreshed = db.volumes.filter(snapshot=snap).one()
        assert refreshed.ref.record_ref != first
        assert refreshed.metadata == db.describe(hit.ref)["viz"]
        np.testing.assert_array_equal(db.fetch(hit.ref).value["values"], db.fetch(refreshed.ref).value["values"])


@pytest.mark.parametrize("storage", ["inline", "hdf5"])
def test_camera_projection_and_nested_pipeline_outputs_keep_their_receipt(tmp_path, storage):
    sim = write_snapshot(tmp_path / "particles")
    source, _ = plans()
    camera = Camera((6, 6, 6), (0, 0, 1), (12, 12), 12, (3, 2))
    recipe = Pipeline({"cube": source, "maps": Pipeline({"column": source.project(camera)})})
    codec = viz.HDF5Storage(tmp_path, threshold_bytes=0) if storage == "hdf5" else None
    with Database(tmp_path / "results.sqlite", codec=codec) as db:
        ref = recipe.run(sim).save(db)
        volume = db.volumes.filter().one()
        image = db.images.filter(method="cic").one()
        assert volume.ref == image.ref and volume.ref.record_ref == ref
        assert volume.output_path == ("cube",)
        assert image.output_path == ("maps", "column")
        assert volume.metadata["storage"] == image.metadata["storage"] == storage
        assert db.images.filter(storage=storage).one().metadata == image.metadata
        if storage == "hdf5":
            assert volume.metadata["external"]["uri"] != image.metadata["external"]["uri"]
            assert len(list(tmp_path.glob("*.h5"))) == 2
        outputs = {tuple(item["output"]): item for item in db.describe(ref)["viz_outputs"]}
        assert outputs == {volume.output_path: volume.metadata, image.output_path: image.metadata}
        assert image.metadata["axes"] == ["vertical", "horizontal"]
        assert db.fetch(image.ref).value["maps"]["column"].shape == tuple(image.metadata["shape"])
