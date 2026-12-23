"""Portable Voronoi measurements keep physical fields and defer spatial indexing."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, InMemoryResultStore, VoronoiData
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.imaging.volume import Camera, TransferFunction, VoronoiVolume
from pynbodyext.properties import VoronoiMeasurement


@pytest.fixture
def gas():
    sim = pynbody.new(gas=2)
    sim.properties.update(a=0.5, h=0.7, boxsize=pynbody.units.Unit("2800 pc a h^-1"))
    sim["pos"] = SimArray([[0, 0, -700], [0, 0, 700]], "pc a h^-1")
    sim["rho"] = SimArray([1.0, 3.0], "Msol kpc^-3 a^-3 h^2")
    sim["temp"] = SimArray([1.0, 9.0], "K")
    return sim


def test_measure_and_store_without_building_an_index(monkeypatch, gas):
    def fail(*args, **kwargs):
        pytest.fail("Measuring or restoring gas must not build a spatial index.")

    store = InMemoryResultStore(codec=ValueCodec(portable_only=True))
    job = VoronoiMeasurement(["rho", "temp"])
    with monkeypatch.context() as scope:
        scope.setattr("pynbodyext.util.voronoi.cKDTree", fail)
        measured = job(gas, store=store)
        restored = job(gas, store=store, reuse=True)
    gas["pos"][:] = 0
    gas["temp"][:] = 0
    gas["rho"][:] = 0
    camera = Camera([0, 0, 0], [0, 0, 1], 1, 2, (3, 2))
    for data in (measured, restored):
        assert isinstance(data, VoronoiData)
        assert set(data) == {"sites", "boxsize", "rho", "temp"}
        assert data.boxsize is None
        assert data.sites.sim is None and data["rho"].sim is None
        np.testing.assert_allclose(data.sites.in_units("kpc")[:, 2], [-0.5, 0.5])
        np.testing.assert_allclose(data["rho"].in_units("Msol kpc^-3"), [3.92, 11.76])
        density = data.project(camera, field="rho", batch_size=2)
        assert density.units.ratio("Msol kpc^-2") == pytest.approx(1)
        np.testing.assert_allclose(density.data, 15.68)
        mean = data.project(camera, field="temp", statistic="mean", weight_field="rho")
        assert mean.units.ratio("K") == pytest.approx(1)
        np.testing.assert_allclose(mean.data, 7)
        assert not hasattr(data, "_index")


def test_mutable_configuration_is_frozen_and_replayable(gas):
    fields = ["rho", "temp"]
    side = SimArray([2000.0, 3000.0, 4000.0], "pc")
    job = VoronoiMeasurement(fields, boxsize=side)
    key = job.signature_key
    fields.clear()
    side[:] = -1
    assert key == VoronoiMeasurement(("rho", "temp"), boxsize=(2, 3, 4)).signature_key
    assert key != VoronoiMeasurement(("rho", "temp"), boxsize=2).signature_key
    assert key != VoronoiMeasurement("rho", boxsize=(2, 3, 4)).signature_key
    for plan in (job, CalculatorBase.from_key(key)):
        data = plan(gas)
        assert set(data) == {"sites", "boxsize", "rho", "temp"}
        np.testing.assert_allclose(data.boxsize.in_units("kpc"), [2, 3, 4])
        np.testing.assert_allclose(data.sites[:, 2], [3.5, 0.5])


def test_explicit_cosmological_box_uses_current_snapshot_context(gas):
    size = pynbody.units.Unit("2800.12345 pc a h^-1")
    job = CalculatorBase.from_key(VoronoiMeasurement(boxsize=size).signature_key)
    for scale in (0.5, 0.75):
        gas.properties["a"] = scale
        data = job(gas)
        np.testing.assert_allclose(data.boxsize, 2.80012345 * scale / 0.7, rtol=1e-13)


def test_masks_survive_encoding_reconstruction_and_rendering():
    sites = SimArray([[0, 0, -500], [0, 0, 500]], "pc")
    temp = np.ma.array(SimArray([100, 200], "K"), mask=[False, True])
    data = VoronoiData.from_fields(sites, temp=temp, rho=[1, 3])
    sites[:] = 0
    temp[:] = 0
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(data))
    camera = Camera([0, 0, 0], [0, 0, 1], 1, 2, 1)
    assert np.isnan(data["temp"][1])
    np.testing.assert_allclose(data.project(camera, field="temp", statistic="coverage").data, 0.5)
    transfer = TransferFunction().constant(color="white", weight_field="temp", reference="100 K")
    frame = data.render(camera, transfer, batch_size=1)
    np.testing.assert_allclose(frame.rgb, 1)
    np.testing.assert_allclose(frame.coverage, 0.5)
    scene = data.with_gradients("rho", limit=False)
    assert isinstance(scene, VoronoiVolume)
    np.testing.assert_allclose(scene.project(camera, field="rho").data, 4)
    assert not hasattr(data, "_gradients")


def test_mask_containers_preserve_geometry_units_but_missing_sites_are_invalid(gas):
    sites = np.ma.array(SimArray([[0, 0, 1000]], "pc"), mask=False)
    box = np.ma.array(SimArray([2000, 3000, 4000], "pc"), mask=False)
    data = VoronoiData.from_fields(sites, rho=[1], boxsize=box)
    np.testing.assert_array_equal(data.sites, [[0, 0, 1]])
    np.testing.assert_array_equal(data.boxsize, [2, 3, 4])
    np.testing.assert_array_equal(VoronoiMeasurement(boxsize=box)(gas).boxsize, data.boxsize)
    sites.mask[0, 0] = True
    with pytest.raises(ValueError, match="mask"):
        VoronoiData.from_fields(sites, rho=[1])


def test_require_nonempty_gas_and_distinct_generators():
    mixed = pynbody.new(gas=2, star=1)
    mixed.gas["rho"] = SimArray([1, 2], "Msol kpc^-3")
    mixed.gas["pos"] = SimArray([[0.0, 0, 0], [1, 0, 0]], "kpc")
    with pytest.raises(ValueError, match="gas"):
        VoronoiMeasurement()(mixed)
    gas_only = VoronoiMeasurement().filter(FamilyFilter("gas"))
    np.testing.assert_array_equal(CalculatorBase.from_key(gas_only.signature_key)(mixed)["rho"], [1, 2])
    with pytest.warns(UserWarning, match="no particles"), pytest.raises(ValueError, match="nonempty"):
        VoronoiMeasurement()(mixed.gas[:0])
    with pytest.raises(ValueError, match="distinct"):
        VoronoiMeasurement(boxsize=1)(mixed.gas)
    with pytest.raises(ValueError, match="real value"):
        VoronoiMeasurement("pos")(mixed.gas)


@pytest.mark.parametrize("fields", [(), ("rho", "rho"), ("sites",), ("boxsize",), ("",), ("bad name",), (1,)])
def test_invalid_gas_names(fields):
    with pytest.raises(ValueError, match="field"):
        VoronoiMeasurement(fields)


@pytest.mark.parametrize("box", [0, -1, [2, 3], [2, 3, np.nan], np.ma.array([2, 3, 4], mask=[1, 0, 0])])
def test_invalid_box_rejected_before_freezing(box):
    with pytest.raises(ValueError):
        VoronoiMeasurement(boxsize=box)


@pytest.mark.data
def test_restored_cosmobox_measurement_matches_independent_full_box_column(_test_data):
    # Reference from the lower envelope of all generator distances in test_voronoi_simulations.
    sim = pynbody.load(_test_data / "arepo" / "cosmobox_015.hdf5")
    box = sim.properties["boxsize"]
    side = float(box.in_units("kpc", **sim.conversion_context()))
    plan = CalculatorBase.from_key(VoronoiMeasurement("rho", boxsize=box).signature_key)
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(plan(sim.gas)))
    del sim
    camera = Camera([side / 2, 0, 0], [1, 0, 0], side, side, 1)
    column = data.project(camera, field="rho")
    assert column.data[0, 0] * column.units.ratio("Msol kpc^-2") == pytest.approx(1722352.814776095, rel=1e-9)
