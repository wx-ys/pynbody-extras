"""Replay mixed scalar and mass grids through Calculator, VolumePost and Database."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_viz_interpolation import METHODS, integrated

from pynbodyext import viz
from pynbodyext.calculate import CalculatorBase, ImagePlan, Post


@pytest.fixture
def gas():
    sim = pynbody.new(gas=8)
    sim["pos"] = SimArray(np.random.default_rng(1023).random((8, 3)), "kpc")
    sim["mass"] = SimArray(np.arange(1.0, 9.0), "Msol")
    sim["temp"] = SimArray(np.arange(10.0, 18.0), "K")
    return sim


def test_original_single_field_recipe_hash():
    source = viz.VoronoiMeasurement(("mass", "temp"), boxsize=1.0)
    plan = viz.resample(source, method="dtfe", mass="mass", resolution=(2, 3, 2))
    assert plan.operation == "value.voronoi_resample"
    assert plan.to_signature().hash == "fa99161dc6447fd824141206581ed9457b5097aa756eb4db2c7b0897bca65c27"


@pytest.mark.parametrize("method", METHODS)
def test_mixed_volume_recipe_freezes_names_and_preserves_post_operations(gas, method):
    gas["dust"] = SimArray(np.arange(8.0) ** 2 / 10, "Msol")
    gas["metal"] = SimArray(np.full(8, np.nan), "1")
    source = viz.VoronoiMeasurement(("mass", "temp", "dust", "metal"), boxsize=1.0)
    fields = ["temp", "metal"]
    masses = {"density": "mass", "dust_density": "dust"}
    settings = {"method": method, "resolution": [2, 3, 2], "fields": fields, "masses": masses}
    plan = viz.resample(source, **settings)
    assert isinstance(plan, viz.VolumePlan)
    assert plan.operation == "value.voronoi_resample_fields"
    assert plan.settings["conservative"] is True
    assert plan.settings["fields"] == (("temp", "temp"), ("metal", "metal"))
    assert isinstance(plan.settings["masses"], tuple)
    assert dict(plan.settings["masses"]) == masses
    key = plan.signature_key
    assert viz.resample(source, **settings, conservative=False).signature_key != key
    masses["density"], masses["dust_density"] = "dust", "mass"
    assert viz.resample(source, **settings).signature_key != key
    fields.clear()
    settings["resolution"][0] = 9
    assert plan.signature_key == key
    replay = CalculatorBase.from_key(key)
    assert replay.signature_key == key and replay.settings == plan.settings
    grid = replay(gas)
    assert isinstance(grid, viz.VolumeData) and grid.periodic
    direct = Post.available()["voronoi_resample_fields"](**plan.settings).apply(source(gas))
    for name, units in [("temp", "K"), ("metal", "1"), ("density", "Msol kpc^-3"), ("dust_density", "Msol kpc^-3")]:
        assert grid[name].shape == (2, 3, 2)
        assert grid[name].units.ratio(units) == pytest.approx(1)
        np.testing.assert_allclose(grid[name], direct[name])
    assert np.isnan(grid["metal"]).all() and np.isfinite(grid["temp"]).all()
    assert integrated(grid, "density") == pytest.approx(36)
    assert integrated(grid, "dust_density") == pytest.approx(14)
    plane = replay.post.smooth(sigma="180 pc", field="temp").slice("z", 1, field="temp")
    assert isinstance(plane, ImagePlan)
    expected = grid.smooth("180 pc", field="temp")["temp"]
    np.testing.assert_allclose(CalculatorBase.from_key(plane.signature_key)(gas).data, expected[:, :, 1].T)
    camera = viz.Camera([0.5] * 3, [0, 0, 1], 1, 1, (2, 3))
    image = replay.project(camera, field="density")(gas)
    assert image.units.ratio("Msol kpc^-2") == pytest.approx(1)
    assert image.data.sum() / 6 == pytest.approx(36)


def test_field_only_recipe_detaches_physical_edges_and_bounds(gas):
    source = viz.VoronoiMeasurement("temp")
    box = SimArray([[0.0] * 3, [1000.0] * 3], "pc")
    edges = SimArray([0.0, 250.0, 1000.0], "pc")
    plan = viz.resample(
        source, method="natural_neighbor", fields={"temperature": "temp"}, bounds=box, edges=(edges,) * 3
    )
    box[:] = 0
    edges[:] = 0
    assert plan.settings["bounds"] == ((0.0,) * 3, (1.0,) * 3)
    assert plan.settings["edges"] == ((0.0, 0.25, 1.0),) * 3
    assert plan.settings["conservative"] is False
    grid = CalculatorBase.from_key(plan.signature_key)(gas)
    assert not grid.periodic
    single = viz.resample(
        source(gas), method="natural_neighbor", field="temp", bounds=plan.settings["bounds"], edges=grid.edges
    )
    np.testing.assert_allclose(grid["temperature"], single["values"])


def test_masses_only_recipe_can_request_pointwise_density_on_a_crop(gas):
    source = viz.VoronoiMeasurement("mass", boxsize=1.0)
    edges = ([0.25, 0.75], [0, 0.3, 1], [0, 1])
    plan = viz.resample(source, method="dtfe", masses=("mass",), edges=edges, conservative=False)
    assert plan.settings["masses"] == (("mass", "mass"),) and plan.settings["fields"] == ()
    grid = CalculatorBase.from_key(plan.signature_key)(gas)
    assert not grid.periodic
    density = viz.interpolate(source(gas), method="dtfe", mass="mass")
    np.testing.assert_allclose(grid["mass"][0, :, 0], density.sample([[0.5, 0.15, 0.5], [0.5, 0.65, 0.5]]))


def test_multifield_recipe_validates_static_settings():
    operation = Post.available()["voronoi_resample_fields"]
    for fields, masses, conservative in [
        (None, None, False),
        ((), {}, False),
        (["temp"], None, True),
        (["temp"], {"temp": "mass"}, True),
        ({"axes": "temp"}, None, False),
    ]:
        with pytest.raises(ValueError):
            operation("dtfe", 2, None, fields, masses, None, conservative)
    with pytest.raises(TypeError):
        operation("dtfe", 2, None, None, ("mass",), None, 1)
    with pytest.raises(ValueError):
        operation("dtfe", 2, None, None, ("mass",), [[0] * 3, [1] * 3], True)
    with pytest.raises(TypeError, match="VoronoiData"):
        operation("dtfe", 2, None, None, ("mass",), None, True).apply({})


@pytest.mark.parametrize("method", METHODS)
def test_multifield_hdf5_and_sqlite_reopen_with_partial_reads_and_recipe(gas, method, tmp_path):
    from pynbodyext import Database

    # A real file-backed gas snapshot gives this recipe a stable input identity.
    path = tmp_path / "snapshot_003"
    (tmp_path / "units.param").write_text("dKpcUnit = 1\ndMsolUnit = 1\nbComove = 0\n")
    gas["vel"] = SimArray(np.zeros((len(gas), 3)), "km s^-1")
    gas.properties["time"] = 0.0
    gas.write(fmt=pynbody.snapshot.tipsy.TipsySnap, filename=str(path))
    sim = pynbody.load(str(path))
    sim.physical_units()
    source = viz.VoronoiMeasurement(("mass", "temp"), boxsize=1.0)
    plan = viz.resample(source, method=method, fields=("temp",), masses={"density": "mass"}, resolution=(2, 3, 2))
    db_path = tmp_path / "results.sqlite"
    storage = viz.HDF5Storage(tmp_path / "grids", threshold_bytes=0, portable_only=True)
    with Database(db_path, codec=storage) as db:
        ref = plan.run(sim).save(db)
        assert plan.run(sim, database=db).from_store
    with Database(db_path, codec=storage, read_only=True) as db:
        hit = db.volumes.filter(field="density", storage="hdf5").one()
        assert hit.ref.record_ref == ref
        assert set(hit.metadata["fields"]) == {"temp", "density"}
        region = (slice(0, 1), slice(1, 3), slice(None))
        crop = viz.load(db, hit, fields=["temp"], region=region)
        assert "density" not in crop and not crop.periodic
        assert crop["temp"].units.ratio("K") == pytest.approx(1)
        saved = db.fetch(ref)
        assert isinstance(saved.calculator, viz.VolumePlan)
        assert saved.calculator.signature_key == plan.signature_key
        replay = saved.calculator(sim)
        assert replay.periodic and integrated(replay, "density") == pytest.approx(36)
        np.testing.assert_allclose(crop["temp"], replay["temp"][region])
        np.testing.assert_allclose(saved.value["density"], replay["density"])
