"""Reuse physical geometry and check multi-field grid conservation across blocks."""

import io
from math import prod
from types import SimpleNamespace

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.imaging.volume import _dtfe, _sibson
from pynbodyext.imaging.volume._mesh_grid import _Deposits
from pynbodyext.imaging.volume.voronoi import VoronoiVolume

SIDE = np.array([1.2, 2.1, 0.8])
EDGES = tuple(s * (np.linspace(0, 1, n) ** 1.7 - 0.41) for s, n in zip(SIDE, (6, 4, 5), strict=True))


def source():
    rng = np.random.default_rng(7805)
    n = 51
    return viz.VoronoiData.from_fields(
        rng.random((n, 3)) * SIDE,
        boxsize=SIDE,
        temp=SimArray(rng.normal(size=n) + 10, "K"),
        missing=np.ma.array(rng.random(n), mask=np.arange(n) == 4),
        mass=SimArray(rng.lognormal(size=n), "Msol"),
        trace=SimArray(np.eye(n)[3] * 1e30, "kg"),
    )


def integrate(data):
    return np.einsum("ijk,i,j,k", data, *(np.diff(a) for a in EDGES))


def test_scene_owns_one_dtfe_index_and_detaches_fields(monkeypatch):
    calls = []
    build = _dtfe.DelaunayMesh.__init__

    def count(self, index, **options):
        calls.append(index)
        build(self, index, **options)

    monkeypatch.setattr(_dtfe.DelaunayMesh, "__init__", count)
    data = source()
    scene = viz.scene(data)
    a = scene.interpolate(method="dtfe", field="temp")
    b = scene.interpolate(method="dtfe", mass="mass")
    cam = viz.Camera(SIDE / 2, (0, 0, 1), 1, 1, (5, 3))
    viz.mesh_slice(scene, cam, method="dtfe", mass="mass")
    assert len(calls) == 1
    index = viz.prepare_mesh(scene, method="dtfe")
    assert isinstance(index, viz.MeshIndex)
    original = a.sample(data.sites)
    data["temp"][:] = -100
    other = index.with_fields(temp=SimArray(np.arange(51.0), "K"))
    rebound = other.interpolate(field="temp")
    np.testing.assert_allclose(rebound.sample(data.sites), np.arange(51.0), atol=1e-11)
    np.testing.assert_array_equal(a.sample(data.sites), original)
    np.testing.assert_allclose(index.interpolate(mass="mass").site_volumes, b.site_volumes)
    assert len(calls) == 1
    with pytest.raises(ValueError):
        index.with_fields(temp=np.ones(5))
    viz.interpolate(data, method="dtfe", field="temp")
    assert len(calls) == 2


def test_parallel_dtfe_preparation_reuses_ordered_blocks(monkeypatch):
    monkeypatch.setattr(_dtfe, "_BLOCK_SIZE", 30)
    data = source()
    scene = viz.scene(data)
    prepared = scene.prepare_mesh(method="dtfe", workers=2)
    again = scene.prepare_mesh(method="dtfe")
    single = viz.prepare_mesh(data, method="dtfe")
    assert prepared._tetra is again._tetra
    np.testing.assert_array_equal(prepared.site_volumes, single.site_volumes)
    queries = np.random.default_rng(60).random((95, 3)) * SIDE
    for actual, reference in zip(prepared.weights(queries), single.weights(queries), strict=True):
        np.testing.assert_array_equal(actual, reference)
    for bad in (False, 0, 1.5):
        with pytest.raises(ValueError):
            scene.prepare_mesh(method="dtfe", workers=bad)
    with pytest.raises(ValueError):
        scene.prepare_mesh(method="natural_neighbor", workers=2)


@pytest.mark.parametrize("method", ["natural_neighbor", "dtfe"])
def test_index_weights_accept_physical_length_units(method):
    index = viz.prepare_mesh(source(), method=method)
    xyz = np.random.default_rng(502).random((4, 3)) * SIDE
    expected = index.weights(xyz)
    actual = index.weights(SimArray(xyz * 1000, "pc"))
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=2e-13)
    with pytest.raises(ValueError):
        index.weights(xyz[0])
    with pytest.raises(ValueError):
        index.interpolate(field="temp").as_fields(("a", "b"))


@pytest.mark.parametrize("method", ["natural_neighbor", "dtfe"])
def test_multifield_samples_once_per_batch_and_preserves_units(method, monkeypatch):
    data = source()
    calls = []
    module = _sibson if method == "natural_neighbor" else _dtfe.DelaunayMesh
    old = module.weights

    def counted(*args):
        calls.append(1)
        return old(*args)

    monkeypatch.setattr(module, "weights", counted)
    model = viz.interpolate(data, method=method, fields={"T": "temp", "gap": "missing"}, masses={"rho": "mass"})
    assert isinstance(model, viz.MeshFields)
    xyz = np.array(data.sites[:12]).reshape(2, 6, 3)
    actual = model.sample(xyz, batch_size=5)
    assert len(calls) == 3
    assert tuple(actual) == ("T", "gap", "rho")
    assert actual["T"].units.ratio("K") == pytest.approx(1)
    assert actual["rho"].units.ratio("Msol kpc^-3") == pytest.approx(1)
    assert np.isnan(actual["gap"][0, 4]) and np.isfinite(actual["T"]).all()
    for name in actual:
        assert actual[name].shape == (2, 6)
        np.testing.assert_allclose(actual[name], model[name].sample(xyz), equal_nan=True)
    assert model.sample(np.empty((0, 3)))["T"].shape == (0,)
    assert model.sample(xyz[0, 0])["rho"].shape == ()


@pytest.mark.parametrize("method", ["natural_neighbor", "dtfe"])
def test_blocked_remap_is_global_and_spooled_once(monkeypatch, method):
    data = source()
    model = viz.interpolate(data, method=method, fields=["temp"], masses={"rho": "mass", "metals": "trace"})
    reference = viz.resample(model, edges=EDGES, batch_size=17)
    for name in ("temp", "rho", "metals"):
        separate = viz.resample(model[name], edges=EDGES, batch_size=23)
        np.testing.assert_allclose(reference[name], separate["values"], rtol=3e-12)
    plan = model.grid(edges=EDGES)
    seen = []
    old = model.geometry.weights

    def counted(xyz):
        seen.append(len(xyz))
        return old(xyz)

    monkeypatch.setattr(model.geometry, "weights", counted)
    shape = (5, 3, 4)
    for scratch in (io.BytesIO(), None):
        seen.clear()
        target = {k: np.empty(shape) for k in plan.units}
        visits = np.zeros(shape)
        for region, block in plan.blocks(block_shape=(2, 2, 3), batch_size=5, scratch=scratch, cache_bytes=0):
            visits[region] += 1
            for name, value in block.items():
                target[name][region] = value
        assert sum(seen) == prod(shape) * (2 if scratch is None else 1)
        assert max(seen) <= 5
        np.testing.assert_array_equal(visits, 1)
        for name in target:
            np.testing.assert_allclose(target[name], reference[name], rtol=3e-12)
        np.testing.assert_allclose(integrate(target["rho"]), np.asarray(data["mass"]).sum(), rtol=2e-12)
        np.testing.assert_allclose(integrate(target["metals"]), np.asarray(data["trace"].in_units("Msol")).sum())
    with pytest.raises(ValueError, match="period"):
        model.grid(edges=(EDGES[0][1:], *EDGES[1:]))


def test_natural_neighbor_volumes_reused_and_scalar_samples_never_conserved(monkeypatch):
    calls = []
    original = VoronoiVolume.cell_geometry

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(VoronoiVolume, "cell_geometry", counted)
    index = viz.prepare_mesh(source(), method="natural_neighbor")
    model = index.interpolate(fields=("temp",), masses={"rho": "mass", "tracer": "trace"})
    assert len(calls) == 1
    grid = viz.resample(model, resolution=1)
    np.testing.assert_allclose(grid["temp"].item(), model.sample(SIDE / 2)["temp"])
    assert len(calls) == 1
    with pytest.raises(ValueError, match="mass"):
        viz.resample(index, fields=["temp"], resolution=1, conservative=True)


@pytest.mark.parametrize("method", ["natural_neighbor", "dtfe"])
def test_missed_site_on_internal_edge_of_shifted_grid(method):
    x = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7])
    sites = np.column_stack((x, np.full((len(x), 2), 0.5)))
    volume = viz.VoronoiVolume(sites, boxsize=1, mass=(x == 0.3).astype(float))
    edges = ([-0.4, 0.3, 0.6], [0, 1], [0, 1])
    grid = viz.resample(volume, method=method, mass="mass", edges=edges)
    np.testing.assert_allclose(grid["values"][:, 0, 0] * np.diff(edges[0]), [0, 1])


def test_many_missed_sites_in_one_voxel_retain_small_masses():
    n = 30001
    index = SimpleNamespace(sites=np.random.default_rng(197).random((n, 3)), side=np.ones(3))
    model = SimpleNamespace(geometry=SimpleNamespace(_index=index))
    plan = SimpleNamespace(model=model, shape=(1,) * 3, edges=(np.arange(2),) * 3, widths=(np.ones(1),) * 3)
    deposits = _Deposits(plan, plan.shape, np.ones(n, dtype=bool))
    out = np.zeros(plan.shape)
    deposits.add(0, (slice(0, 1),) * 3, out, np.r_[1e16, np.ones(n - 1)])
    assert out.item() == 1e16 + 30000


def test_finite_mixed_grid_preserves_unsupported_rows_and_mass():
    data = viz.VoronoiVolume(np.eye(4, 3), temp=[1, 1, 1, 1], mass=[1, 2, 3, 4])
    model = viz.interpolate(data, method="dtfe", fields=["temp"], masses={"rho": "mass"})
    grid = viz.resample(model, resolution=3)
    assert np.isnan(grid["temp"][-1, -1, -1])
    assert grid["rho"][-1, -1, -1] == 0
    assert np.sum(grid["rho"]) / 27 == pytest.approx(10)
    assert np.isnan(viz.resample(model, resolution=3, conservative=False)["rho"][-1, -1, -1])


@pytest.mark.parametrize("method", ["natural_neighbor", "dtfe"])
def test_mesh_slices_share_batches_and_geometry(method, monkeypatch):
    geometry = viz.prepare_mesh(source(), method=method)
    model = geometry.interpolate(fields={"T": "temp"}, masses={"density": "mass"})
    camera = viz.Camera(SIDE / 2, (0, 0, 1), 1, 1, (7, 4))
    calls = []
    original = geometry.weights

    def instrument(points):
        calls.append(len(points))
        return original(points)

    monkeypatch.setattr(geometry, "weights", instrument)
    maps = viz.mesh_slices(model, camera, batch_size=9)
    assert calls == [9, 9, 9, 1]
    assert tuple(maps) == model.names
    for key in maps:
        reference = viz.mesh_slice(model[key], camera)
        assert maps[key].image.units == reference.image.units
        np.testing.assert_allclose(maps[key].image.data, reference.image.data)
        np.testing.assert_array_equal(maps[key].boundaries, reference.boundaries)
        np.testing.assert_array_equal(maps[key].cell_ids, reference.cell_ids)
    selected = viz.mesh_slice(geometry, camera, mass="mass")
    np.testing.assert_allclose(maps["density"].image.data, selected.image.data)
    np.testing.assert_allclose(maps["T"].image.data, viz.mesh_slice(model, camera, field="T").image.data)
    with pytest.raises(ValueError):
        viz.mesh_slice(model, camera)


@pytest.mark.parametrize(
    "options",
    [
        {"fields": []},
        {"fields": ["temp", "temp"]},
        {"fields": [1]},
        {"fields": {"edges": "temp"}},
        {"field": "temp", "masses": ["mass"]},
        {"fields": ["temp"], "masses": {"temp": "mass"}},
        {"mass": "mass", "fields": ["temp"]},
        {"fields": [{"a": "temp"}]},
    ],
)
def test_reject_ambiguous_fields(options):
    with pytest.raises((ValueError, TypeError)):
        viz.interpolate(source(), method="dtfe", **options)
