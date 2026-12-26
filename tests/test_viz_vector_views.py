"""Vector reductions follow camera poses, physical ray directions and shared masks."""

import json
from dataclasses import replace

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store import ValueCodec
from pynbodyext.properties import LeafGrid, VoronoiMeasurement


def camera(normal=(0, 0, 1), *, depth=2):
    return viz.Camera((0, 0, 0), normal, 1, depth, (3, 2), north=(0, 1, 0))


def velocity(cam):
    return viz.view(cam).vector("vel", components=("vx", "vy", "vz"))


def mesh():
    return viz.VoronoiVolume(
        [[0, 0, -0.5], [0, 0, 0.5]],
        vx=SimArray([3, 3], "km s^-1"),
        vy=SimArray([9000, 9000], "m s^-1"),
        vz=SimArray([-1, 7], "km s^-1"),
        rho=[1, 3],
    )


@pytest.mark.parametrize("fallback", [False, True])
def test_project_before_reducing_with_one_walk(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr("pynbodyext.imaging.volume.transfer._volume_kernel", lambda name: None)
    gas = mesh()
    calls = []
    trace = gas._trace

    def traced(a, b):
        calls.append(len(a))
        return trace(a, b)

    monkeypatch.setattr(gas, "_trace", traced)
    tf = viz.TransferFunction().constant(color="red", weight_field="rho", reference=1)
    request = (
        velocity(camera())
        .mean("vel.los", weight="rho")
        .std("vel.los", weight="rho")
        .query("vel.horizontal.mean", "vel.vertical.mean", "vel.los.p84.5@rho", "rho.integral")
        .render(tf)
    )
    assert request.source_fields == ("vx", "vy", "vz", "rho")
    obs = viz.scene(gas).observe(request, batch_size=4)
    assert calls == [4, 2]
    assert obs.image("vel.los_mean").units.ratio("km s^-1") == pytest.approx(1)
    np.testing.assert_allclose(obs.image("vel.los_mean").data, 5)
    np.testing.assert_allclose(obs.image("vel.los_std").data, np.sqrt(12))
    np.testing.assert_allclose(obs.image("vel.horizontal.mean").data, 3)
    np.testing.assert_allclose(obs.image("vel.vertical.mean").data, 9)
    np.testing.assert_allclose(obs.image("vel.los.p84.5@rho").data, 7)
    np.testing.assert_allclose(obs.image("rho.integral").data, 4)
    np.testing.assert_array_equal(obs.to_frame().rgb, gas.render(request.camera, tf).rgb)
    reverse = replace(request, camera=camera((0, 0, -1))).apply(gas)
    np.testing.assert_allclose(reverse.image("vel.los_mean").data, -5)
    np.testing.assert_allclose(reverse.image("vel.los_std").data, np.sqrt(12))
    np.testing.assert_allclose(reverse.image("vel.horizontal.mean").data, -3)


def test_camera_timeline_updates_xyz_and_keeps_covariance():
    gas = viz.VoronoiVolume([[0, 0, -1], [0, 0, 1]], vx=[-1, 1], vy=[0, 0], vz=[1, -1])
    start = viz.Camera((0, 0, 0), (0, 0, 1), 1, 2, 1)
    pose = viz.Camera((0, 0, 0), (1, 0, 1), 1, 2, 1)
    template = velocity(start).query("vel.los.disp", "vel.horizontal.disp")
    timeline = viz.VolumeSequence([(0, gas), (1, gas)]).timeline(viz.CameraPath([start, pose]))
    (_, first), (_, second) = viz.observe_timeline(timeline, template)
    np.testing.assert_allclose(first.image("vel.los.disp").data, 1)
    np.testing.assert_allclose(second.image("vel.los.disp").data, 0, atol=1e-14)
    np.testing.assert_allclose(second.image("vel.horizontal.disp").data, np.sqrt(2))


def test_interactive_camera_reprojects_after_recipe_replay():
    gas = mesh()
    request = velocity(camera()).query("vel.los.mean@rho")
    viewer = viz.explore(gas, request, preview_size=2)
    np.testing.assert_allclose(viewer.preview().data, 5)
    viewer.rotate(90, 0)
    replay = viz.replay(json.loads(json.dumps(viewer.export_recipe())), source=gas)
    assert replay.view.vectors == request.vectors
    np.testing.assert_allclose(replay.observe().image("vel.los.mean@rho").data, 3)
    replay.home()
    np.testing.assert_allclose(replay.observe().image("vel.los.mean@rho").data, 5)


def test_grid_common_finite_support_and_empty_rays():
    gas = viz.grid(
        {"vx": np.array([[[2.0, np.nan]]]), "vy": np.array([[[3, 4]]]), "vz": np.array([[[5, 9]]])},
        axes=("x", "y", "z"),
        edges=([-0.5, 0.5], [-1, 1], [-1, 0, 1]),
    )
    cam = viz.Camera((0, 0, 0), (0, 0, 1), 3, 2, (3, 1))
    request = velocity(cam).query("vel.los.coverage", "vel.los.mean", "vel.vertical.mean", "vz.mean")
    obs = request.apply(gas, batch_size=1)
    np.testing.assert_allclose(obs.image("vel.los.coverage").data, [[0, 0.5, 0]])
    np.testing.assert_allclose(obs.image("vel.los.mean").data, [[np.nan, 5, np.nan]])
    np.testing.assert_allclose(obs.image("vel.vertical.mean").data, [[np.nan, 3, np.nan]])
    np.testing.assert_allclose(obs.image("vz.mean").data, [[np.nan, 7, np.nan]])


@pytest.mark.parametrize("kind", ["perspective", "panorama", "fisheye"])
def test_radial_detectors_use_local_tangent_basis_and_global_tiles(kind, tmp_path):
    origin, normal, resolution = (0, 0, 0), (0, 0, 1), (11, 9)
    if kind == "perspective":
        cam = viz.Camera.perspective(origin, normal, (80, 60), 4, resolution, near=1)
    else:
        cam = getattr(viz.Camera, kind)(origin, normal, 4, resolution, near=1)
    gas = viz.VoronoiVolume([[0, 0, 0]], vx=[1], vy=[2], vz=[3])
    request = velocity(cam).query("vel.los.mean", "vel.horizontal.mean", "vel.vertical.mean")
    observed = request.apply(gas, batch_size=7)
    start, end = cam.rays()
    los = (end - start) / 4
    right = np.cross(cam.vertical, los)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    up = np.cross(los, right)
    file = tmp_path / "radial.h5"
    viz.write_tiles(file, gas, request, tile_shape=(5, 4))
    tiled = viz.read_tiles(file)
    assert tiled.vectors == request.vectors
    for name, axis in zip(request.projections, (los, right, up), strict=True):
        expected = (axis @ [1, 2, 3]).reshape(resolution)
        expected[~cam.valid_pixels] = np.nan
        np.testing.assert_allclose(observed.image(name[0]).data, expected.T, atol=2e-14)
        np.testing.assert_allclose(tiled.image(name[0]).data, expected.T, atol=2e-14)


def test_constant_leaf_fields_and_reconstructed_scalar_weight():
    sim = pynbody.new(gas=1)
    sim["pos"] = SimArray([[0, 0, 0]], "kpc")
    sim["mass"] = SimArray([1], "Msol")
    tree = LeafGrid([-1] * 3, [1] * 3, min_depth=1, max_depth=1)(sim)
    for i, field in enumerate(("vx", "vy", "vz"), start=1):
        tree[field] = SimArray(np.full(len(tree["volume"]), i), "km s^-1")
    obs = viz.scene(tree).observe(velocity(camera()).query("vel.los.mean"))
    np.testing.assert_allclose(obs.image("vel.los.mean").data, 3)
    gas = mesh().with_gradients(gradients={"rho": [[0, 0, 1], [0, 0, 1]]}, limit=False)
    # Half-cell paths sample the gradients asymmetrically, integrating to 5/8 and 11/8.
    result = velocity(camera(depth=1)).query("vel.los.mean@rho", "vel.los.std@rho").apply(gas)
    np.testing.assert_allclose(result.image("vel.los.mean@rho").data, 4.5)
    np.testing.assert_allclose(result.image("vel.los.std@rho").data, np.sqrt(13.75))


def test_portable_vectors_and_unchanged_scalar_schema(tmp_path):
    base = viz.view(camera()).integral("rho")
    assert set(base.to_dict()) == {"version", "camera", "projections", "transfer", "bands"}
    assert base.to_dict()["version"] == 1 and base.apply(mesh()).vectors == ()
    components = ["vx", "vy", "vz"]
    view = base.vector("vel", components=components).mean("vel.los")
    components.reverse()
    assert view.vectors == (("vel", ("vx", "vy", "vz")),)
    codec = ValueCodec(portable_only=True)
    restored = codec.decode(json.loads(json.dumps(codec.encode(view))))
    assert restored.to_dict() == view.to_dict()
    assert viz.View.from_dict(json.loads(json.dumps(view.to_dict()))).to_dict() == view.to_dict()
    sim = pynbody.new(gas=2)
    sim["pos"] = SimArray([[0, 0, -0.5], [0, 0, 0.5]], "kpc")
    sim["vel"] = SimArray([[1, 2, 3], [4, 5, 6]], "km s^-1")
    sim["rho"] = SimArray([1, 2], "Msol kpc^-3")
    source = VoronoiMeasurement(("vx", "vy", "vz", "rho"))
    plan = view(source)
    assert plan.signature_key != base.vector("vel", components=components).mean("vel.los")(source).signature_key
    result = CalculatorBase.from_key(plan.signature_key)(sim)
    store = viz.HDF5Storage(tmp_path, threshold_bytes=0)
    resumed = store.read(store.write(result))
    assert resumed.vectors == view.vectors
    np.testing.assert_allclose(resumed.image("vel.los_mean").data, 4.5)


def test_reject_invalid_vectors_and_ambiguous_operations():
    base = viz.view(camera())
    for components in ("xyz", ("vx", "vy"), ("vx", "vy", ""), ("vx", "vx", "vz")):
        with pytest.raises(ValueError):
            base.vector("vel", components=components)
    request = velocity(camera())
    with pytest.raises(ValueError, match="distinct"):
        request.vector("vel", components=("a", "b", "c"))
    with pytest.raises(ValueError):
        viz.View.from_dict(dict(request.to_dict(), version=1))
    with pytest.raises(ValueError):
        viz.View.from_dict(dict(request.to_dict(), vectors=[]))
    with pytest.raises(ValueError):
        base.query("vel.los.mean")
    with pytest.raises(ValueError):
        request.query("vel.mag.mean")
    with pytest.raises(ValueError, match="weight"):
        request.mean("rho", weight="vel.los")
    with pytest.raises(ValueError, match="transfer"):
        request.render(viz.TransferFunction().constant(color="blue", weight_field="vel.los", reference=1))
    bad = viz.VoronoiVolume([[0, 0, 0]], vx=[1], vy=SimArray([2], "K"), vz=[3])
    with pytest.raises(ValueError, match="unit"):
        request.mean("vel.los").apply(bad)
    gradients = mesh().with_gradients(gradients={"vx": [[0, 0, 1], [0, 0, 1]]}, limit=False)
    with pytest.raises(ValueError, match="gradient|reconstruct"):
        request.mean("vel.los").apply(gradients)


@pytest.mark.parametrize("external", [False, True])
def test_database_vector_metadata_and_scalar_compatibility(tmp_path, external):
    from pynbodyext import Database

    (tmp_path / "units.param").write_text("dKpcUnit = 1\ndMsolUnit = 1\nbComove = 0\n")
    sim = pynbody.new(gas=2)
    sim["pos"] = SimArray([[0, 0, -0.5], [0, 0, 0.5]], "kpc")
    sim["vel"] = SimArray([[1, 2, 3], [4, 5, 6]], "km s^-1")
    sim["mass"] = SimArray([1, 2], "Msol")
    sim.properties["time"] = 0.0
    sim.write(fmt=pynbody.snapshot.tipsy.TipsySnap, filename=str(tmp_path / "particles"))
    gas = pynbody.load(str(tmp_path / "particles")).gas
    gas.physical_units()
    request = velocity(camera()).query("vel.los.mean")
    source = VoronoiMeasurement(request.source_fields)
    path = tmp_path / "results.sqlite"
    codec = viz.HDF5Storage(tmp_path, threshold_bytes=0) if external else None
    with Database(path, codec=codec) as db:
        vector = request(source).run(gas).save(db)
        scalar = viz.view(camera()).mean("vz")(source).run(gas).save(db)
    with Database(path, read_only=True) as db:
        assert "vectors" not in db.describe(scalar)["viz"]
        hit = db.observations.filter(field="vel.los.mean").one()
        assert hit.ref.record_ref == vector
        assert hit.metadata["vectors"] == [["vel", ["vx", "vy", "vz"]]]
    with Database(path, read_only=True, codec=codec) as db:
        obs = db.fetch(hit.ref).value
        assert obs.vectors == request.vectors
        np.testing.assert_allclose(obs.image("vel.los.mean").data, db.fetch(scalar).value.image("vz_mean").data)


def test_arepo_example_matches_explicit_camera_projection(tmp_path):
    import h5py
    from test_arepo import _write

    from examples.viz_arepo import observe

    snapshot = tmp_path / "snap_198.hdf5"
    _write(snapshot)
    velocities = np.array([[2, -4, 6], [8, 4, 0], [10, 10, -2], [0, 0, 0]])
    with h5py.File(snapshot, "r+") as file:
        file["PartType0/Velocities"][:] = velocities
        file["PartType0/Density"][:] = [1, 2, 4, 8]
    bulk = (1, 2, 3)
    obs = observe(snapshot, center=(0, 0, 0), width=1, resolution=5, normal=(3, 2, 1), bulk=bulk)
    cam = viz.Camera.from_dict(obs.camera)
    # At a=0.25 and h=0.5 the first three generators are inside 2 kpc,
    # including one across the periodic boundary. Apply the former recipe.
    velocity = velocities[:3] * 0.5 - bulk
    gas = viz.VoronoiVolume(
        [[-0.5, 0, 0], [0, 0, 0], [1.5, 0, 0]],
        rho=SimArray(np.array([1, 2, 4]) * 1.6e11, "Msol kpc^-3"),
        los=SimArray(velocity @ cam.normal, "km s^-1"),
        u=SimArray(velocity @ cam.horizontal, "km s^-1"),
        v=SimArray(velocity @ cam.vertical, "km s^-1"),
    )
    old = (
        viz.view(cam)
        .integral("rho", name="Sigma")
        .mean("los", weight="rho", name="velocity")
        .std("los", weight="rho", name="sigma_v")
        .peak_depth("rho", name="depth")
        .mean("u", weight="rho", name="U")
        .mean("v", weight="rho", name="V")
        .apply(gas)
    )
    assert obs.vectors == (("vel", ("vx", "vy", "vz")),)
    assert obs.images.keys() == old.images.keys()
    for name, expected in old.images.items():
        assert obs.image(name).units == expected.units
        np.testing.assert_allclose(obs.image(name).data, expected.data, rtol=2e-13, atol=2e-14)


def test_arepo_view_is_invariant_to_physical_units(tmp_path):
    from test_arepo import _write

    from examples.viz_arepo import observe

    path = tmp_path / "snap_198.hdf5"
    _write(path)
    out = observe(
        path,
        center=SimArray([0., 0., 0.], "pc"),
        width=SimArray(1000., "pc"),
        resolution=1,
        bulk=SimArray([0., 0., 1000.], "m s^-1"),
    )
    np.testing.assert_allclose(out.image("velocity").data, 3.)
