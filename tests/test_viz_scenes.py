"""A scene keeps bin recipes, measured arrays and live particle sources distinct."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate import Bin1D, Bin2D, Bin3D, CalculatorBase, ImagePlan, VolumeData, VolumePlan, VoronoiData
from pynbodyext.plot.image import ImageData
from pynbodyext.imaging.volume import Camera, TransferFunction


@pytest.fixture
def gas():
    sim = pynbody.new(gas=24)
    xyz = np.indices((4, 3, 2)).reshape(3, -1).T
    sim["pos"] = SimArray((xyz + 0.5) * 1000, "pc")
    sim["mass"] = SimArray(1.0 + xyz @ [1, 10, 100], "Msol")
    sim["rho"] = SimArray(1.0 + xyz @ [1, 10, 100], "Msol kpc^-3")
    sim["hsml"] = SimArray(np.full(24, 0.3), "kpc")
    return sim


def axes():
    return tuple(Bin1D(key, "0 kpc", f"{n} kpc", n) for key, n in zip("xyz", (4, 3, 2), strict=True))


def camera():
    return Camera((2, 1.5, 1), (0, 0, 1), (4, 3), 2, (4, 3))


def test_bin_sources_preserve_evaluation_mode_and_signed_recipes(gas):
    x, y, z = axes()
    xy, cube = Bin2D(x, y), Bin3D(z, x, y)
    key = "mass.sum.density"
    direct = viz.image(xy, key=key)
    via = viz.grid(cube, key=key)
    expected = direct(gas)
    assert isinstance(direct, ImagePlan) and isinstance(via, VolumePlan)
    assert direct.signature_key == xy[key].image.signature_key
    assert via.signature_key == cube[key].volume.signature_key
    for source in (xy, xy(gas), xy.select(key)(gas)):
        view = viz.scene(source, key=key)
        plan = view.image()
        image = plan(gas) if isinstance(plan, ImagePlan) else plan
        np.testing.assert_allclose(image.data, expected.data)
    for source in (cube, cube(gas), cube.select(key)(gas)):
        view = viz.scene(source, key=key)
        plan = view.project(camera())
        image = plan(gas) if isinstance(plan, ImagePlan) else plan
        np.testing.assert_allclose(image.data * image.units.ratio(expected.units), expected.data)
    projected = viz.scene(cube[key]).project(camera()).psf(fwhm="250 pc").gini()
    assert CalculatorBase.from_key(projected.signature_key)(gas) == pytest.approx(projected(gas))
    restored = viz.scene(via.run(gas))
    assert isinstance(restored.source, VolumeData)
    image = restored.project(camera())
    np.testing.assert_allclose(image.data * image.units.ratio(expected.units), expected.data)


def test_scene_render_and_observe_bind_or_evaluate(gas):
    recipe = viz.scene(Bin3D(*axes()), key="mass.sum.density")
    measured = viz.scene(recipe.source.run(gas))
    transfer = TransferFunction().constant(color="red")
    request = viz.view(camera()).integral(name="projected").render(transfer)
    plan = recipe.observe(request)
    assert isinstance(plan, viz.RenderPlan)
    assert isinstance(recipe.render(camera(), transfer), viz.RenderPlan)
    output = measured.source.observe(request)
    assert isinstance(output, viz.Observation)
    frame = measured.render(camera(), transfer)
    assert viz.scene(frame).source is frame
    np.testing.assert_allclose(viz.image(frame, key="R").data, frame.rgb[..., 0])
    np.testing.assert_allclose(measured.observe(request).to_frame().rgb, frame.rgb)
    np.testing.assert_allclose(plan(gas).to_frame().rgb, frame.rgb)
    np.testing.assert_allclose(viz.scene(plan.run(gas)).image(key="projected").data, output.image("projected").data)
    assert viz.image(plan, key="projected").signature_key == plan.image("projected").signature_key


def test_render_band_selection_preserves_plans_and_prefers_named_maps(gas):
    recipe = viz.scene(Bin3D(*axes()), key="mass.sum.density")
    transfer = TransferFunction().constant(color="red")
    request = viz.view(camera()).integral(name="r").render(transfer, bands=("i", "r", "g"))
    plan = recipe.observe(request)
    assert viz.image(plan, key="r").signature_key == plan.image("r").signature_key
    selected = viz.scene(plan, key="i").image()
    assert selected.signature_key == plan.band("i").signature_key
    result = plan.run(gas)
    assert viz.image(result, key="r") is result.value.image("r")
    assert viz.scene(result).image(key="i") is result.value.band("i")
    np.testing.assert_array_equal(
        CalculatorBase.from_key(selected.signature_key)(gas).data, result.value.band("i").data
    )
    for source in (plan, result, recipe.observe(viz.view(camera()).integral())):
        with pytest.raises(KeyError, match="missing"):
            viz.image(source, key="missing")


def test_render_only_band_selection_matches_a_frame(gas):
    recipe = viz.scene(Bin3D(*axes()), key="mass.sum.density")
    transfer = TransferFunction().constant(color="red")
    plan = recipe.render(camera(), transfer)
    output = plan(gas)
    assert viz.image(output, key="R") is output.band("R")
    np.testing.assert_array_equal(viz.image(plan, key="R")(gas).data, viz.image(output.to_frame(), key="R").data)


def test_recipe_render_explains_when_to_set_batch_size():
    recipe = viz.scene(Bin3D(*axes()), key="mass.sum.density")
    transfer = TransferFunction().constant(color="red")
    with pytest.raises(TypeError, match="batch_size on a measured scene"):
        recipe.render(camera(), transfer, batch_size=1)
    with pytest.raises(TypeError, match="batch_size on a measured scene"):
        recipe.observe(viz.view(camera()).render(transfer), batch_size=1)


@pytest.mark.parametrize("kind", ["grid", "voronoi", "path", "slice"])
def test_elapsed_time_is_not_a_ray_batch_size(kind):
    source = viz.scene(np.ones((4, 3, 2)), edges=tuple(np.arange(n + 1) for n in (4, 3, 2)))
    transfer = TransferFunction().constant(color="red")
    size = np.timedelta64(2, "s")
    with pytest.raises(ValueError, match="batch_size"):
        if kind == "grid":
            source.render(camera(), transfer, batch_size=size)
        elif kind == "voronoi":
            viz.VoronoiVolume([[0, 0, 1], [0, 0, 2]], values=[1, 3]).project(camera(), batch_size=size)
        elif kind == "path":
            next(viz.CameraPath([camera()]).render(source, transfer, batch_size=size))
        else:
            viz.mesh_slice(source, camera(), field="values", batch_size=size)


def test_scene_slice_bound_and_measured(gas):
    scene = viz.scene(Bin3D(*axes()), key="mass.sum.density")
    measured = viz.scene(scene.source(gas))
    plane = scene.slice("z", 1)
    assert isinstance(plane, ImagePlan)
    np.testing.assert_array_equal(plane(gas).data, measured.slice("z", 1).data)
    with pytest.raises(TypeError, match="Cartesian"):
        viz.scene(gas).voronoi().slice("z", 1)


def test_joint_camera_and_render_protocol():
    gas = viz.VoronoiVolume([[0, 0, -1], [0, 0, 1]], rho=[1, 3])
    stars = viz.StellarLayer([[0, 0, -1.5], [0, 0, 0], [0, 0, 1.5]], np.eye(3))
    camera = Camera([0, 0, 0], [0, 0, 1], 1, 4, 1)
    tf = TransferFunction().opacity("rho", reference=1)
    joint = viz.scene(viz.JointScene(gas, stars))
    obs = joint.observe(viz.view(camera).integral("rho").render(tf))
    np.testing.assert_allclose(obs.image("rho").data, 8)
    np.testing.assert_allclose(joint.project(camera, field="rho").data, 8)
    np.testing.assert_allclose(obs.to_frame().rgb[0, 0], np.exp(-np.array([0.5, 2, 6.5])))
    assert isinstance(gas, viz.Renderable)
    frame = next(viz.CameraPath([camera]).render(joint, tf))
    np.testing.assert_allclose(frame.rgb, obs.to_frame().rgb)


@pytest.mark.parametrize("method", ["ngp", "cic", "sph"])
def test_particle_grid_uses_existing_deposits(gas, method):
    particles = viz.scene(gas)
    cartesian = particles.grid(
        width=("4000 pc", 3, "2 kpc"), center=(2, 1.5, 1), resolution=(4, 3, 2), method=method, smooth_field="hsml"
    )
    assert isinstance(cartesian.source, VolumeData)
    np.testing.assert_allclose(
        cartesian.project(camera()).data, [[102, 104, 106, 108], [122, 124, 126, 128], [142, 144, 146, 148]]
    )
    tf = TransferFunction().constant(color="red")
    assert cartesian.render(camera(), tf).rgb.shape == (3, 4, 3)
    mesh = particles.voronoi(fields=("rho",))
    assert isinstance(mesh.source, VoronoiData)
    np.testing.assert_allclose(mesh.project(camera()).data, cartesian.project(camera()).data)
    assert mesh.render(camera(), tf).rgb.shape == (3, 4, 3)


def test_image_array_units_edges_masks_and_row_order():
    data = SimArray(np.arange(6).reshape(2, 3), "pc")
    masked = np.ma.array(data, mask=np.asarray(data) == 3)
    img = viz.image(masked, units="kpc", edges=(SimArray([0, 1, 4], "yr"), SimArray(np.arange(4), "pc")))
    assert img.shape == (2, 3) and img.x_units.ratio("pc") == 1 and img.y_units.ratio("yr") == 1
    assert img.units.ratio("kpc") == pytest.approx(1)
    assert np.isnan(img.data[1, 0])
    assert img.data[1, 1] == pytest.approx(0.004)
    assert viz.scene(img).image() is img
    assert viz.scene(np.asarray(data)).image().shape == (2, 3)
    xy = viz.image(data, axes=("x", "y"), edges=(np.arange(3), np.arange(4)), mask=np.asarray(data) == 3)
    assert xy.shape == (3, 2) and np.isnan(xy.data[0, 1])
    np.testing.assert_array_equal(xy.x_edges, [0, 1, 2])
    data[:] = 0
    assert img.data[1, 1] == pytest.approx(0.004)


def test_grid_and_scene_from_arrays():
    edges = tuple(np.arange(n + 1) for n in (4, 3, 2))
    data = np.ones((4, 3, 2))
    imported = viz.grid({"rho": data}, edges=edges, units={"rho": "Msol kpc^-3"})
    assert isinstance(imported, VolumeData)
    assert viz.grid(imported) is imported
    assert isinstance(viz.scene(data, edges=edges, units="K").source, VolumeData)
    assert isinstance(viz.scene(data[0]).source, ImageData)
    np.testing.assert_allclose(viz.scene(imported).project(camera(), field="rho").data, 2)


def test_named_bin_columns_share_verified_grid(gas):
    x, y, z = axes()
    cube = Bin3D(y, z, x)(gas)
    fields = {"rho": cube["mass.sum.density"], "N": cube["count"]}
    data = viz.grid(fields, periodic=True)
    assert data.periodic and data.axes == ("y", "z", "x")
    np.testing.assert_allclose(data["N"], 1)
    np.testing.assert_allclose(viz.scene(fields).project(camera(), field="N").data, 2)
    with pytest.raises(ValueError, match="align"):
        viz.grid({**fields, "m": Bin3D(x, y, z)(gas)["mass.sum"]})
    for options in ({"edges": data.edges}, {"units": "K"}, {"axes": data.axes}):
        with pytest.raises(TypeError):
            viz.grid(fields, **options)
    with pytest.raises(TypeError):
        viz.grid({**fields, "mean": np.zeros_like(np.asarray(data["N"]))}, edges=data.edges)


def test_no_silent_loss_of_geometry_or_depth(gas):
    x, y, z = axes()
    cube = Bin3D(x, y, z)
    with pytest.raises((TypeError, ValueError)):
        viz.scene(cube)
    with pytest.raises((TypeError, ValueError)):
        viz.grid(np.ones((4, 3, 2)))
    with pytest.raises((TypeError, ValueError)):
        viz.grid(cube["count"], units="K")
    with pytest.raises((TypeError, ValueError)):
        viz.image(cube(gas)["count"])
    with pytest.raises((TypeError, ValueError)):
        viz.image(viz.image(np.ones((2, 3))), units="K")
    for options in ({"axes": "xx"}, {"mask": np.zeros((2, 2), bool)}, {"edges": ([0, 1], [0, 1, 2])}):
        with pytest.raises(ValueError):
            viz.image(np.ones((2, 3)), **options)
    with pytest.raises((TypeError, ValueError)):
        viz.scene(Bin2D(x, y)["count"]).project(camera())
    with pytest.raises((TypeError, ValueError)):
        viz.scene(gas).project(camera())
    for width, resolution in ((0, 2), (1, 0), (-1, 1), ("1 kpc", True), ((1, 2), 3)):
        with pytest.raises((TypeError, ValueError)):
            viz.scene(gas).grid(width=width, resolution=resolution)
