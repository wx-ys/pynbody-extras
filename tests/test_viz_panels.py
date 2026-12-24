"""Measured scientific panels, screen layers and one-ray inspection."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.collections import QuadMesh
from matplotlib.colors import LogNorm
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.viz import panels


@pytest.fixture(autouse=True)
def close_plots():
    before = set(plt.get_fignums())
    yield
    for f in set(plt.get_fignums()) - before:
        plt.close(f)


def observation():
    x, y, z = np.indices((4, 3, 2))
    values = 1.0 + x + 10 * y + 100 * z
    volume = viz.grid(
        {"rho": values, "vx": values * 0 + 1, "vy": values * 0 + 2000, "vz": values * 0 + 3},
        edges=tuple(np.arange(n + 1) for n in values.shape),
        axes=("x", "y", "z"),
        units={"rho": "K", "vx": "km s^-1", "vy": "m s^-1", "vz": "km s^-1"},
    )
    cam = viz.Camera([2, 1.5, 1], [0, 0, 1], [4, 3], 2, [4, 3])
    view = viz.view(cam).mean("rho", name="T").integral("rho", name="column")
    for k in ("vx", "vy", "vz"):
        view = view.mean(k, name=k)
    return volume, cam, viz.scene(volume).observe(view)


def test_select_maps_and_bands_on_one_registered_detector(tmp_path):
    volume, cam, _ = observation()
    request = viz.view(cam).integral("rho", name="G").render(viz.TransferFunction().constant(color=(1, 0, 0)))
    obs = viz.scene(volume).observe(request)
    assert list(panels(obs).axes) == ["G"]
    path = tmp_path / "mixed.h5"
    viz.write_tiles(path, volume, request, tile_shape=(2, 2))
    window = viz.read_tiles(path, fields=["G"], bands=["R", "G"])
    for source in (obs, window):
        for grid in (
            panels(source, fields={"gas": "G", "light": "R"}),
            viz.partition(source, fields={"gas": "G", "light": "R"}, regions=[["gas", "light"]]),
        ):
            np.testing.assert_array_equal(grid["gas"].image.data, source.image("G").data)
            np.testing.assert_array_equal(grid["light"].image.data, source.band("R").data)
            assert not np.array_equal(grid["gas"].image.data, source.band("G").data)
    roi = (-1, 1, -1, 1)
    detail = viz.scene(volume).observe(request.subview(roi, resolution=8))
    inset = panels(obs, fields=["R"])["R"].inset(roi, detail=detail, bounds=(0, 0, 0.5, 0.5))
    np.testing.assert_array_equal(inset.image.data, detail.band("R").data)


def test_common_units_single_positive_scale_does_not_change_source():
    a = viz.ImageData(np.array([[0.0, 1.0, 2.0], [3.0, 4.0, np.nan]]), units="km s^-1")
    b = viz.ImageData(np.array([[0.0, 500.0], [5000.0, -1.0]]), units="m s^-1")
    grid = panels({"a": a, "b": b}, shared=True, style={"norm": "log", "cmap": "magma"}, unit="km s^-1")
    norm = grid["a"].artist.norm
    assert norm is grid["b"].artist.norm
    assert isinstance(norm, LogNorm)
    assert (norm.vmin, norm.vmax) == pytest.approx((0.5, 5))
    assert len(grid.figure.axes) == 3
    assert grid["b"].image.data[0, 1] == pytest.approx(0.5)
    assert b.data[0, 1] == 500
    assert grid.axes["a"] is grid["a"].ax
    grid.figure.canvas.draw()
    with pytest.raises(ValueError, match="unit"):
        panels({"a": a, "b": b.with_data(b.data, units="K")}, shared=True)
    with pytest.raises(ValueError, match="unit"):
        panels({"a": a, "b": b.with_data(b.data, units=None)}, shared=True)


def test_measured_layers_reuse_image_geometry_and_preserve_measurement(monkeypatch):
    volume, cam, obs = observation()
    original = obs.image("T").data.copy()

    def no_rays(*args, **kwargs):
        pytest.fail("Redrawing existing measurements must not trace rays")

    monkeypatch.setattr(viz.Camera, "rays", no_rays)
    grid = panels(obs, fields=["T", "column"], styles={"T": "inferno", "column": {"norm": "log"}})
    p = grid["T"]
    assert p.artist.get_cmap().name == "inferno"
    p.text("z=0")
    p.scalebar("500 pc")
    ring = p.aperture("250 pc", center=(1, 0))
    assert ring.radius == pytest.approx(0.25)
    assert tuple(ring.center) == (1, 0)
    points = SimArray([[3000, 1500, 1000], [2000, 1500, 3100], [6000, 1500, 500]], "pc")
    np.testing.assert_allclose(p.particles(points).get_offsets(), [[1, 0]])
    halos = p.halos(points, SimArray([250, 500, 750], "pc"))
    assert len(halos) == 1 and halos[0].radius == pytest.approx(0.25)
    p.contour("column", levels=[114.0, 121.0])
    arrows = p.vectors("vx", "vy", "vz", step=2)
    np.testing.assert_allclose(arrows.U, np.ones(4))
    np.testing.assert_allclose(arrows.V, 2)
    p.streamlines("vx", "vy", density=0.3)
    grid.figure.canvas.draw()
    np.testing.assert_array_equal(obs.image("T").data, original)
    with pytest.raises(ValueError, match="unit"):
        p.vectors("vx", "T")
    with pytest.raises(ValueError):
        p.halos(points, [1, 2])
    with pytest.raises(ValueError):
        p.vectors("vx", "vy", step=0)


def test_uneven_cells_require_registered_overlays_and_physical_labels():
    image = viz.ImageData(
        np.arange(6).reshape(2, 3), x_edges=[0, 1, 2, 4], y_edges=[0, 1, 2], x_units="kpc", y_units="kpc"
    )
    p = panels({"test": image})["test"]
    assert isinstance(p.artist, QuadMesh)
    q = p.vectors(image, image)
    np.testing.assert_allclose(q.X, [0.5, 1.5, 3] * 2)
    with pytest.raises(ValueError, match="uniform"):
        p.streamlines(image, image)
    with pytest.raises(ValueError, match="edge|grid"):
        p.contour(viz.ImageData(image.data, extent=(0, 4, 0, 2), x_units="kpc", y_units="kpc"))
    with pytest.raises(ValueError, match="camera"):
        p.particles([[1, 2, 3]])
    plain = panels({"test": viz.ImageData(image.data)})["test"]
    with pytest.raises(ValueError):
        plain.scalebar("1 kpc")
    with pytest.raises(ValueError):
        p.aperture("-3 pc")


def test_oblique_orientation_and_camera_mismatch():
    volume, camera, obs = observation()
    cam = viz.Camera(camera.center, [0, 0, 1], (4, 3), 2, (4, 3), north=[1, 0, 0])
    with pytest.raises(ValueError, match="camera"):
        panels(obs, camera=cam)
    with pytest.raises(ValueError, match="edge|grid"):
        panels({"T": viz.ImageData(np.zeros((3, 4)))}, camera=cam)
    p = panels({"T": obs.image("T")}, camera=cam)["T"]
    vec = p.vectors(obs.image("vx"), obs.image("vy"), obs.image("vz"))
    np.testing.assert_allclose(vec.U, -2)
    np.testing.assert_allclose(vec.V, 1)
    sky = viz.Camera.panorama(camera.center, [0, 0, 1], 1, (8, 4))
    image = viz.mesh_slice(volume, sky, field="rho").image
    sky_panel = panels({"sky": image}, camera=sky)["sky"]
    with pytest.raises(ValueError, match="orthographic"):
        sky_panel.scalebar("1 kpc")
    with pytest.raises(ValueError, match="orthographic"):
        sky_panel.particles([[0, 0, 0]])


def test_click_and_explicit_pixel_share_one_ray_and_update_in_place():
    volume, cam, obs = observation()
    grid = panels(obs, fields=("T", "column"), colorbar=False)
    _, ax = plt.subplots()
    link = grid.link_ray(volume, field="rho", ax=ax, pixel=(2, 1))
    np.testing.assert_allclose(link.profile.samples["rho"], [13.0, 113.0])
    profile = link.select((3, 2))
    np.testing.assert_allclose(profile.samples["rho"], [24.0, 124.0])
    assert len(ax.lines) == 1
    grid.figure.canvas.draw()
    x, y = grid["column"].ax.transData.transform((-1.5, 0))
    click = MouseEvent("button_press_event", grid.figure.canvas, x, y, button=1)
    grid.figure.canvas.callbacks.process("button_press_event", click)
    assert link.pixel == (0, 1)
    np.testing.assert_allclose(link.profile.samples["rho"], [11.0, 111.0])
    assert len(ax.lines) == 1
    link.disconnect()
    link.select((2, 1))
    grid.figure.canvas.callbacks.process("button_press_event", click)
    assert link.pixel == (2, 1)
    with pytest.raises(ValueError, match="pixel"):
        link.select((4, 0))
    with pytest.raises(ValueError, match="camera"):
        panels({"a": obs.image("T")}).link_ray(volume, field="rho")


def test_supplied_axes_constant_log_data_and_nan_holes():
    fig, (left, right) = plt.subplots(1, 2)
    img = viz.ImageData(np.array([[0.0, np.nan], [1.0, 1.0]]))
    style = {"norm": "log", "bad": "gray"}
    grid = panels({"map": img}, axes={"map": left}, style=style)
    assert grid.figure is fig
    grid.figure.canvas.draw()
    with pytest.raises(ValueError, match="axes"):
        panels({"a": img, "b": img}, axes={"a": right, "b": right})
    with pytest.raises(ValueError, match="positive"):
        panels({"map": img.with_data(np.zeros((2, 2)))}, style=style)


def test_tiled_preview_links_real_global_ray(tmp_path):
    from pynbodyext.viz.tiles import read_tiles, write_tiles

    source, camera, _ = observation()
    path = tmp_path / "detector.h5"
    write_tiles(path, source, viz.view(camera).mean("rho", name="T"), tile_shape=(2, 2))
    window = read_tiles(path, fields=["T"], region=(slice(1, 3), slice(1, 4)), level=1)
    fig, (map_ax, profile_ax) = plt.subplots(1, 2)
    grid = panels(window, axes={"T": map_ax})
    link = grid.link_ray(source, field="rho", ax=profile_ax, pixel=(1, 0))
    assert link.pixel == (1, 0) and link.detector_pixel == (3, 1)
    np.testing.assert_allclose(link.profile.samples["rho"], [14.0, 114.0])
    x, y = map_ax.transData.transform((0, 0.25))
    click = MouseEvent("button_press_event", fig.canvas, x, y, button=1)
    fig.canvas.callbacks.process("button_press_event", click)
    assert link.pixel == (0, 0) and link.detector_pixel == (1, 1)
    np.testing.assert_allclose(link.profile.samples["rho"], [12.0, 112.0])
    with pytest.raises(ValueError, match="window|pixel"):
        link.select((2, 0))
    assert link.pixel == (0, 0)
    np.testing.assert_allclose(map_ax.lines[0].get_xdata(), [-0.5])
    np.testing.assert_allclose(map_ax.lines[0].get_ydata(), [0])


def test_rejected_initial_profile_does_not_leak_axes_or_markers():
    volume, _, obs = observation()
    grid = panels(obs, fields=["T"])
    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="pixel"):
        grid.link_ray(volume, field="rho", pixel=(8, 0))
    assert not grid["T"].ax.lines
    assert set(plt.get_fignums()) == before


def test_zero_and_missing_vectors_do_not_force_invalid_arrow_scaling():
    import warnings

    image = viz.ImageData(np.array([[0.0, np.nan], [0.0, 0.0]]))
    grid = panels({"field": image})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        grid["field"].vectors(image, image)
        grid.figure.canvas.draw()


def test_uneven_preview_exposes_last_detector_pixel_for_clicks(tmp_path):
    source, camera, _ = observation()
    path = tmp_path / "preview.h5"
    viz.write_tiles(path, source, viz.view(camera).mean("rho", name="T"))
    window = viz.read_tiles(path, fields=["T"], region=(slice(0, 3), slice(1, 4)), level=1)
    grid = panels(window)
    link = grid.link_ray(source, field="rho")
    ax = grid["T"].ax
    grid.figure.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), [-1, 2])
    np.testing.assert_allclose(ax.get_ylim(), [-1.5, 1.5])
    x, y = ax.transData.transform((1.5, 1.0))
    event = MouseEvent("button_press_event", grid.figure.canvas, x, y, button=1)
    grid.figure.canvas.callbacks.process(event.name, event)
    assert link.detector_pixel == (3, 2)
    np.testing.assert_allclose(link.profile.samples["rho"], [24, 124])


def test_uneven_map_respects_an_explicit_viewport():
    fig, ax = plt.subplots()
    ax.set_xlim(8, 5)
    image = viz.ImageData(np.ones((2, 2)), x_edges=[5, 6, 8], y_edges=[10, 15, 30])
    panels({"map": image}, axes={"map": ax})
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xlim(), [8, 5])
    np.testing.assert_allclose(ax.get_ylim(), [10, 30])


def test_overlay_registration_uses_each_maps_own_cosmology():
    def image(a, extent):
        edges = [-extent, 0, extent]
        return viz.ImageData(
            np.arange(4.0).reshape(2, 2),
            x_edges=edges,
            y_edges=edges,
            x_units="kpc a h^-1",
            y_units="kpc a h^-1",
            units="km s^-1",
            conversion_context={"a": a, "h": 0.5},
        )

    camera = viz.Camera((0, 0, 0), (0, 0, 1), 4, 1, (2, 2))
    fields = {"base": image(0.25, 4), "aligned": image(0.5, 2), "wider": image(0.5, 4)}
    panel = panels(fields, fields=["base"], camera=camera)["base"]
    with pytest.raises(ValueError, match="edge|grid"):
        panel.vectors("wider", "wider")
    with pytest.raises(ValueError, match="edge|grid"):
        panel.contour("wider")
    arrows = panel.vectors("aligned", "aligned")
    np.testing.assert_allclose(arrows.X, [-2, 2, -2, 2])
    panel.contour("aligned", levels=[1])


@pytest.mark.parametrize("stretch", ["log", "sqrt", "asinh"])
@pytest.mark.parametrize("bounds", [{}, {"vmin": 1.0}, {"vmax": 1.0}])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_constant_stretched_panel_has_invertible_scale(stretch, bounds):
    data = viz.ImageData(np.ones((2, 2)))
    grid = panels({"value": data}, style={"stretch": stretch, **bounds})
    grid.figure.canvas.draw()
    norm = grid["value"].artist.norm
    assert norm.vmin < norm.vmax
    for key, value in bounds.items():
        assert getattr(norm, key) == value
    np.testing.assert_allclose(norm.inverse(norm(data.data)), data.data)


def test_particle_selection_preserves_point_style_and_single_rgb():
    _, _, obs = observation()
    panel = panels(obs, fields=["T"])["T"]
    positions = [[5, 1.5, 1], [2, 1.5, 1], [2, 1.5, 3]]
    points = panel.particles(positions, s=[10, 20, 30], color=["red", "lime", "blue"], alpha=[0.1, 0.2, 0.3])
    single = panel.particles(positions, color=(0.1, 0.2, 0.3), alpha=[0.1, 0.2, 0.3])
    hidden = panel.particles(positions[::2], color=["red", "lime"], alpha=[0.1, 0.3])
    panel.ax.figure.canvas.draw()
    np.testing.assert_allclose(points.get_sizes(), [20])
    np.testing.assert_allclose(points.get_facecolors(), [[0, 1, 0, 0.2]])
    np.testing.assert_allclose(single.get_facecolors(), [[0.1, 0.2, 0.3, 0.2]])
    assert not len(hidden.get_offsets())


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        ({}, (0, 9)),
        ({"norm": "linear"}, (0, 9)),
        ({"norm": "log"}, (4, 9)),
        ({"vmin": 0.0}, (0, 9)),
        ({"norm": LogNorm(vmin=1.0)}, (1, 9)),
        ({"norm": "log", "vmin": 2, "vmax": 20}, (2, 20)),
    ],
)
def test_tile_browser_recovers_from_blank_preview(tmp_path, style, expected):
    values = np.zeros((8, 8, 1))
    values[1, 1, 0], values[2, 2, 0] = 4, 9
    source = viz.grid(values, axes=("x", "y", "z"), edges=(np.arange(9), np.arange(9), [0, 1]))
    camera = viz.Camera((4, 4, 0.5), (0, 0, 1), 8, 1, (8, 8))
    path = tmp_path / "sparse.h5"
    viz.write_tiles(path, source, viz.view(camera).mean(name="value"))
    browser = viz.TileBrowser(path, "value", max_side=2, **style)
    np.testing.assert_array_equal(browser.window.image("value").data, 0)
    # A single nonzero pixel must be distinguishable from the log-masked background.
    if style.get("norm") == "log":
        browser.ax.set_xlim(-4, -2, emit=False)
        browser.ax.set_ylim(-4, -2)
        browser.ax.figure.canvas.draw()
        colors = browser.artist.get_facecolors()
        assert colors[0, 3] == 0 and colors[-1, 3] > 0
    browser.ax.set_xlim(-3, -1, emit=False)
    browser.ax.set_ylim(-3, -1)
    browser.ax.figure.canvas.draw()
    norm = browser.artist.norm
    assert browser.artist.get_clim() == expected
    colors = browser.artist.get_facecolors()
    assert not np.array_equal(colors[0], colors[-1])
    browser.ax.set_ylim(1, 3)
    assert browser.artist.norm is norm
    assert browser.artist.get_clim() == expected
    browser.disconnect()


def test_repeated_measurement_and_registered_insets_do_not_retrace(monkeypatch):
    volume, cam, obs = observation()
    roi = (0.0, 2.0, -1.0, 0.0)
    child_cam = viz.Camera((3, 1, 1), cam.normal, (2, 1), 2, (8, 4))
    detail = viz.scene(volume).observe(viz.view(child_cam).mean("rho", name="T"))

    def no_rays(*args, **kwargs):
        pytest.fail("Displaying a child measurement must reuse the recorded image")

    monkeypatch.setattr(viz.Camera, "rays", no_rays)
    grid = panels(obs, fields={"full": "T", "copy": "T"}, scale_groups=[("full", "copy")], unit="0.001 K")
    assert grid["full"].artist.norm is grid["copy"].artist.norm
    panel = grid["full"]
    crop = panel.inset(roi, bounds=(0.1, 0.6, 0.3, 0.3), indicator=True)
    high = panel.inset(roi, bounds=(0.6, 0.1, 0.3, 0.3), detail=detail, indicator=True)
    assert high.camera.to_dict() == child_cam.to_dict()
    assert crop.camera.to_dict() == cam.to_dict()
    assert high.artist.norm is panel.artist.norm is crop.artist.norm
    assert high.indicator.rectangle.get_bbox().bounds == (0, -1, 2, 1)
    assert high.ax.get_xlim() == (-1, 1) and high.ax.get_ylim() == (-0.5, 0.5)
    assert crop.ax.get_xlim() == (0, 2) and crop.ax.get_ylim() == (-1, 0)
    assert high.image.shape == (4, 8)
    np.testing.assert_allclose(high.image.data, 1000 * detail.image("T").data)
    np.testing.assert_allclose(high.particles([[3, 1, 1]]).get_offsets(), [[0, 0]])
    grid.figure.canvas.draw()


def test_inset_rejects_mismatched_observation_before_creating_axes():
    volume, cam, obs = observation()
    roi = (0.0, 2.0, -1.0, 0.0)
    child = viz.Camera((3, 1, 1), cam.normal, (2, 1), 2, (8, 4))
    rotated = viz.Camera((3, 1, 1), cam.normal, (2, 1), 2, (8, 4), north=(1, 0, 0))
    panel = panels(obs, fields=["T"])["T"]
    for view in (
        viz.view(child).mean("vx", name="T"),
        viz.view(child).integral("rho", name="T"),
        viz.view(child).mean("rho", name="T", weight="vx"),
        viz.view(child).mean("rho", name="other"),
        viz.view(rotated).mean("rho", name="T"),
        viz.view(cam).mean("rho", name="T"),
    ):
        bad = viz.scene(volume).observe(view)
        with pytest.raises(ValueError):
            panel.inset(roi, bounds=(0.1, 0.6, 0.3, 0.3), detail=bad)
    assert not panel.ax.child_axes
    plain = panels({"T": obs.image("T")}, camera=cam)["T"]
    with pytest.raises(ValueError):
        plain.inset(roi, bounds=(0.1, 0.6, 0.3, 0.3), detail=obs)
    assert not plain.ax.child_axes


def test_inset_checks_vector_definition_and_cooriented_oblique_footprint():
    volume, _, _ = observation()
    parent = viz.Camera([2, 1.5, 1], [1, 2, 3], [4, 3], 2, [4, 3], north=[0, 1, 0])
    roi = (0.2, 0.7, -0.25, 0.5)
    scene = viz.scene(volume)
    view = viz.view(parent).vector("v", components=("vx", "vy", "vz")).mean("v.los", name="speed")
    panel = panels(scene.observe(view))["speed"]
    child = view.subview(roi, resolution=(10, 6))
    bad = viz.view(child.camera).vector("v", components=("vy", "vx", "vz")).mean("v.los", name="speed")
    with pytest.raises(ValueError, match="definition"):
        panel.inset(roi, detail=scene.observe(bad), bounds=(0, 0, 0.3, 0.3))
    assert not panel.ax.child_axes
    zoom = panel.inset(
        SimArray([200.0, 700.0, -250.0, 500.0], "pc"),
        detail=scene.observe(child),
        bounds=(0, 0, 0.3, 0.3),
        indicator=True,
    )
    np.testing.assert_allclose(zoom.indicator.rectangle.get_bbox().bounds, [0.2, -0.25, 0.5, 0.75])
    assert zoom.image.shape == (6, 10)
    panel.ax.figure.canvas.draw()
