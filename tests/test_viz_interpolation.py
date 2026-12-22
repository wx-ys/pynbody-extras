"""Point estimates, mass-conserving grids and signed scientific projections."""

from itertools import product

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate import CalculatorBase, InMemoryResultStore

METHODS = ["natural_neighbor", "dtfe"]
BOX = np.array([2.0, 1.0, 3.0])
BOUNDS = ([-4] * 3, [5] * 3)


def volume():
    rng = np.random.default_rng(758)
    xyz = rng.random((9, 3)) * BOX
    return viz.VoronoiData.from_fields(
        SimArray(xyz * 1000, "pc"),
        boxsize=BOX,
        mass=SimArray(np.arange(9.0), "Msol"),
        temp=SimArray(np.full(9, 40.0), "K"),
    )


def integrated(grid, name="values"):
    dx, dy, dz = (np.diff(np.asarray(e)) for e in grid.edges)
    return np.einsum("ijk,i,j,k", np.asarray(grid[name]), dx, dy, dz)


@pytest.mark.parametrize("method", METHODS)
def test_periodic_samples_mass_and_detector(method):
    data = volume()
    scene = viz.scene(data)
    temp = scene.interpolate(method=method, field="temp")
    point = np.array([0.01, 0.52, 2.75])
    assert temp.sample(point).units.ratio("K") == pytest.approx(1)
    assert temp.sample(point).shape == ()
    np.testing.assert_allclose(temp.sample([point, point + BOX]), 40)
    density = viz.interpolate(scene, method=method, mass="mass")
    assert density.site_values.units.ratio("Msol kpc^-3") == pytest.approx(1)
    assert density.site_volumes.units.ratio("kpc^3") == pytest.approx(1)
    np.testing.assert_allclose(np.asarray(density.site_values) * np.asarray(density.site_volumes), data["mass"])
    assert density.site_volumes.sum() == pytest.approx(6.0)
    np.testing.assert_allclose(density.sample(data.sites), density.site_values, atol=1e-10)
    shifted = SimArray((point + [-2.0, 2.0, -3.0]) * 1000, "pc")
    np.testing.assert_allclose(density.sample(point), density.sample(shifted), rtol=1e-9)
    cam = viz.Camera(point, [0, 0, 1], 1, 2, 1)
    result = viz.mesh_slice(scene, cam, method=method, mass="mass")
    assert result.image.units.ratio("Msol kpc^-3") == pytest.approx(1)
    np.testing.assert_allclose(result.image.data.item(), density.sample(point))
    np.testing.assert_allclose(viz.mesh_slice(density, cam).image.data, result.image.data)


@pytest.mark.parametrize("method", METHODS)
def test_conservative_per_source_nonuniform_shifted_full_box_and_projection(method, tmp_path):
    data = volume()
    density = viz.interpolate(data, method=method, mass="mass")
    edges = ([-0.4, 0.1, 1.6], [0.2, 0.26, 0.6, 1.2], [0, 0.9, 3])
    grid = viz.resample(density, edges=edges, name="rho", batch_size=5)
    assert isinstance(grid, viz.VolumeData) and grid.periodic
    assert integrated(grid, "rho") == pytest.approx(36, rel=2e-12)
    assert np.all(grid["rho"] >= 0)
    np.testing.assert_allclose(viz.resample(density, edges=edges)["values"], grid["rho"], rtol=2e-12)
    with pytest.raises(ValueError, match="complete|period"):
        viz.resample(density, edges=([0, 1], [0, 1], [0, 3]))
    crop = viz.resample(density, edges=([0, 1], [0, 1], [0, 3]), conservative=False)
    assert not crop.periodic
    coarse = viz.resample(density, resolution=1)
    assert integrated(coarse) == pytest.approx(36)
    # Hold fixed the geometry and vary just one site's contribution.
    one = viz.VoronoiData.from_fields(data.sites, boxsize=BOX, mass=np.eye(9)[2])
    assert integrated(viz.resample(one, method=method, mass="mass", resolution=1)) == pytest.approx(1)
    grid = viz.scene(data).resample(method=method, mass="mass", resolution=(3, 2, 2))
    camera = viz.Camera(BOX / 2, [0, 0, 1], BOX[:2], BOX[2], (3, 2))
    view = viz.view(camera).integral().coverage()
    obs = grid.observe(view)
    assert obs.image("values").units.ratio("Msol kpc^-2") == pytest.approx(1)
    assert obs.image("values").data.sum() / 3 == pytest.approx(36)
    file = viz.write_tiles(tmp_path / "interp.h5", grid, view, tile_shape=(1, 2))
    np.testing.assert_allclose(viz.read_tiles(file.path).image("values").data, obs.image("values").data)
    store = viz.HDF5Storage(tmp_path)
    assert integrated(store.read(store.write(grid))) == pytest.approx(36)


def test_finite_tetrahedral_mass_and_hull():
    xyz = np.vstack([np.zeros(3), np.eye(3)])
    data = viz.VoronoiVolume(xyz, mass=SimArray([1, 2, 3, 4], "Msol"), rho=[0, 1, 2, 3])
    dtfe = viz.interpolate(data, method="dtfe", mass="mass")
    np.testing.assert_allclose(dtfe.site_volumes, 1 / 24)
    assert dtfe.sample([0.25] * 3) == pytest.approx(60)
    assert np.isnan(dtfe.sample([1] * 3))
    assert integrated(viz.resample(dtfe, resolution=1)) == pytest.approx(10)
    partial = viz.resample(dtfe, resolution=3, conservative=False)
    assert np.isnan(partial["values"][-1, -1, -1])
    assert viz.interpolate(data, method="dtfe", field="rho").sample([0.25] * 3) == pytest.approx(1.5)


@pytest.mark.parametrize("method", METHODS)
def test_finite_affine_field(method):
    xyz = np.array(list(product((0, 1), repeat=3)), float)
    values = 1 + xyz @ [2.0, 1.0, 3.0]
    data = viz.VoronoiVolume(xyz, temp=SimArray(values, "K"))
    opts = {"bounds": BOUNDS} if method == "natural_neighbor" else {}
    model = viz.interpolate(data, method=method, field="temp", **opts)
    points = np.array([[0.29, 0.52, 0.49], [0.6, 0.6, 0.3]])
    np.testing.assert_allclose(model.sample(points), 1 + points @ [2.0, 1.0, 3.0], rtol=1e-9)
    # Mutating the supplied field after construction cannot change the sampler.
    data["temp"][:] = 100
    np.testing.assert_allclose(model.sample(xyz), values)
    with pytest.raises(ValueError, match="mass"):
        viz.resample(model, resolution=2, conservative=True)


def test_validate_conservation_inputs():
    # Subtracting translated endpoints can lose several ulps of the period.
    periodic = viz.VoronoiVolume([[0.55] * 3], boxsize=1.1, mass=[2.0])
    shifted = viz.resample(periodic, method="natural_neighbor", mass="mass", edges=([100.0, 101.1],) * 3)
    assert shifted.periodic and integrated(shifted) == pytest.approx(2.0)
    data = volume()
    with pytest.raises(ValueError, match="mass"):
        viz.interpolate(data, method="dtfe", mass="mass", field="temp")
    with pytest.raises(ValueError, match="mass"):
        viz.interpolate(data, method="dtfe", mass="temp")
    with pytest.raises(ValueError, match="bounds"):
        viz.interpolate(data, method="natural_neighbor", mass="mass", bounds=BOUNDS)
    for bad in (-1.0, np.nan, np.inf):
        data["mass"][0] = bad
        with pytest.raises(ValueError, match="mass"):
            viz.interpolate(data, method="dtfe", mass="mass")
    finite = viz.VoronoiVolume([[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]], mass=[1.0, 3.0])
    with pytest.raises(ValueError, match="bounds"):
        viz.interpolate(finite, method="natural_neighbor", mass="mass")
    model = viz.interpolate(finite, method="natural_neighbor", mass="mass", bounds=([0] * 3, [1] * 3))
    assert model.sample([0.5] * 3) == pytest.approx(4)
    np.testing.assert_allclose(model.site_volumes, 0.5)
    with pytest.raises(ValueError):
        model.sample([2] * 3)
    for res in (True, 0, 1.5, (1, 1), (2, False, 2)):
        with pytest.raises(ValueError):
            viz.resample(model, resolution=res)


@pytest.mark.parametrize("method", METHODS)
def test_volume_plan_is_replayable(method):
    import pynbody

    source = volume()
    gas = pynbody.new(gas=len(source.sites))
    gas["pos"] = source.sites
    gas["mass"] = source["mass"]
    measured = viz.VoronoiMeasurement("mass", boxsize=BOX)
    plan = viz.resample(measured, method=method, mass="mass", resolution=(3, 2, 2))
    assert isinstance(plan, viz.VolumePlan)
    restored = CalculatorBase.from_key(plan.signature_key)
    assert restored.signature_key == plan.signature_key
    assert (
        plan.signature_key
        != viz.resample(measured, method=method, mass="mass", resolution=(3, 2, 2), conservative=False).signature_key
    )
    grid = restored.run(gas).value
    assert integrated(grid) == pytest.approx(36)
    store = InMemoryResultStore()
    restored(gas, store=store)
    np.testing.assert_allclose(plan(gas, store=store, reuse=True)["values"], grid["values"])
    cam = viz.Camera(BOX / 2, [0, 0, 1], BOX[:2], BOX[2], (3, 2))
    observation = viz.view(cam).integral()(plan.smooth("100 pc")).run(gas).value
    assert observation.image("values").data.sum() / 3 == pytest.approx(36)


def test_nonrepresentable_density_never_discards_mass():
    xyz = np.vstack([np.zeros(3), np.eye(3)])
    data = viz.VoronoiVolume(xyz, mass=[1e-300] * 4)
    for interval in ([-1e9, 1e9], [-1e9, 2e9]):
        with pytest.raises(ValueError, match="mass"):
            viz.resample(data, method="dtfe", mass="mass", edges=(interval,) * 3)
    for value in (1e-300, -1e-300):
        tiny = viz.VoronoiVolume(xyz, mass=SimArray([value] * 4, "kg"))
        with pytest.raises(ValueError, match="mass"):
            viz.interpolate(tiny, method="dtfe", mass="mass")


@pytest.mark.parametrize("method", METHODS)
def test_grid_budget_matches_independent_scatter(method):
    data = volume()
    # Recover the interpolation matrix from separate basis fields. Each site
    # must contribute its own mass, irrespective of nearby high-mass sites.
    xyz = np.indices((2, 2, 2)).reshape(3, -1).T * BOX / 2 + BOX / 4
    basis = []
    for column in np.eye(len(data.sites)):
        mesh = viz.VoronoiVolume(data.sites, boxsize=BOX, basis=column)
        basis.append(viz.interpolate(mesh, method=method, field="basis").sample(xyz))
    weights = np.asarray(basis)
    # A coarse grid has no center inside one DTFE basis in this case.
    # Such a site is assigned to its own voxel, not dropped or spread globally.
    for site in np.flatnonzero(weights.sum(axis=1) == 0):
        voxel = tuple(np.floor(np.asarray(data.sites[site]) * 2 / BOX).astype(int))
        weights[site, np.ravel_multi_index(voxel, (2, 2, 2))] = 1
    expected = (np.asarray(data["mass"]) / weights.sum(axis=1)) @ weights
    grid = viz.resample(data, method=method, mass="mass", resolution=2)
    np.testing.assert_allclose(np.asarray(grid["values"]).ravel() * BOX.prod() / 8, expected, rtol=1e-10)


@pytest.mark.data
@pytest.mark.parametrize("method", METHODS)
def test_agora_cutout_replays_from_database(method, tmp_path, _test_data):
    import pynbody

    from pynbodyext import Database

    sim = pynbody.load(str(_test_data / "arepo" / "agora_100.hdf5"))
    sim.physical_units()
    center = np.median(np.asarray(sim.s["pos"].in_units("kpc")), axis=0)
    xyz = np.asarray(sim.gas["pos"].in_units("kpc"))
    gas = sim.gas[np.max(np.abs(xyz - center), axis=1) < 0.4]
    mass = np.asarray(gas["mass"].in_units("Msol")).sum()
    low, high = center - 0.4, center + 0.4
    bounds = np.stack([low, high]) if method == "natural_neighbor" else None
    axes = tuple(np.linspace(a, b, 6) for a, b in zip(low, high, strict=True))
    plan = viz.resample(viz.VoronoiMeasurement("mass"), method=method, mass="mass", bounds=bounds, edges=axes)
    assert CalculatorBase.from_key(plan.signature_key).signature_key == plan.signature_key
    path = tmp_path / "results.sqlite"
    codec = viz.HDF5Storage(tmp_path / "grids", threshold_bytes=0)
    with Database(path, codec=codec) as db:
        ref = plan.run(gas).save(db, name="mass_grid")
        assert plan.run(gas, database=db).from_store
    with Database(path, codec=codec, read_only=True) as db:
        grid = viz.load(db, ref)
        assert integrated(grid) == pytest.approx(mass, rel=2e-12)
        camera = viz.Camera(center, (0, 0, 1), 0.8, 0.8, 5)
        column = viz.scene(grid).observe(viz.view(camera).integral()).image("values")
        assert column.data.sum() * (0.8 / 5) ** 2 == pytest.approx(mass, rel=2e-12)
