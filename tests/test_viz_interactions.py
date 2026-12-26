"""Check callback lifetimes, recording validation, full resolution data and replay."""

from copy import deepcopy
from dataclasses import replace
from typing import get_type_hints

import matplotlib
import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, MouseEvent
from test_viz_explore import setup_scene

from pynbodyext import viz

matplotlib.use("Agg")


@pytest.fixture()
def axes():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def test_frame_budget_reduces_next_preview_and_preserves_scientific_results(monkeypatch):
    scene, view = setup_scene((48, 24))
    v = viz.explore(scene, view, preview_size=20, fps=10)
    from types import SimpleNamespace

    from pynbodyext.viz import interactive

    clock = iter([0, 2, 10, 10.01, 20, 20.02])
    monkeypatch.setattr(interactive, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    assert v.preview().shape == (10, 20)
    v.rotate(15, 25)
    assert v.preview().shape == (5, 10)
    v.zoom(3)
    assert v.preview().shape == (10, 20)
    full = v.observe()
    assert full.image("rho").shape == (24, 48)
    other = scene.observe(v.view)
    for key in full.images:
        np.testing.assert_allclose(full.image(key).data, other.image(key).data)
    assert v.preview() is full.image("rho")
    assert v.view.camera.resolution == view.camera.resolution


def test_removing_a_stale_link_preserves_a_new_camera_group():
    scene, request = setup_scene((4, 4))
    a, b, c = (viz.explore(scene, request) for _ in range(3))
    first = viz.link(a, b)
    first.remove(b)
    second = viz.link(b, c)
    first.remove(b)
    b.pan(1, 0)
    np.testing.assert_array_equal(b.camera.center, c.camera.center)
    second.disconnect()


def test_timedelta_is_not_a_detector_index_or_count():
    scene, request = setup_scene((4, 4))
    invalid = np.timedelta64(2, "ns")
    for key in ("seed", "cells"):
        with pytest.raises(ValueError, match=key):
            viz.SpatialIndex([[0, 0, 0]], **{key: invalid})
    with pytest.raises(ValueError, match="pixel"):
        viz.ray_profile(scene, request.camera, pixel=(invalid, 0), fields=["rho"])


def test_nearest_image_just_below_half_a_period():
    index = viz.SpatialIndex([[np.nextafter(0.5, 0), 0.25, 0]], boxsize=1)
    cam = viz.Camera((0, 0, 0), (1, 1, 0), 2, 0.6, 2)
    assert index.camera(cam).size == 0


def test_mouse_drag_double_click_and_camera_group(axes):
    scene, view = setup_scene()
    a = viz.explore(scene, view, preview_size=4)
    b = viz.explore(scene, view, field="T")
    link = viz.link(a, b)
    a.show(ax=axes)
    canvas = axes.figure.canvas

    def event(kind, x, y, **kw):
        px, py = axes.transData.transform((x, y))
        canvas.callbacks.process(kind, MouseEvent(kind, canvas, px, py, button=1, **kw))

    event("button_press_event", 0, 0)
    event("motion_notify_event", 0.6, 0.5)
    event("button_release_event", 0.6, 0.5)
    assert not np.allclose(a.camera.normal, [0, 0, 1])
    np.testing.assert_allclose(a.camera.normal, b.camera.normal)
    a.home()
    event("button_press_event", 0.24, 0.24, dblclick=True)
    np.testing.assert_allclose(a.camera.center, [0.25, 0.25, 1.5])
    before = a.camera.center.copy()
    event("button_press_event", 0, 0, key="shift")
    event("motion_notify_event", 0.5, 0)
    event("button_release_event", 0.5, 0)
    assert a.camera.center[0] < before[0]
    a.home()
    px, py = axes.transData.transform((0.0, 0.0))
    canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", canvas, "]", px, py))
    assert a.field == "T"
    a.lock_colors()
    limits = a.artist.get_clim()
    a.zoom(2)
    assert a.artist.get_clim() == limits
    link.disconnect()
    a.disconnect()


def test_shortcuts_leave_matplotlib_navigation_alone(axes):
    scene, view = setup_scene()
    v = viz.explore(scene, view.render(viz.TransferFunction().constant(color="red")))
    v.show(ax=axes)
    canvas = axes.figure.canvas
    px, py = axes.transData.transform((0, 0))

    def press(key):
        canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", canvas, key, px, py))

    try:
        v.rotate(10)
        before = v.export_recipe()
        for key in ("h", "f", "c"):
            press(key)
            assert v.export_recipe() == before
        press("0")
        assert v.camera.to_dict() == view.camera.to_dict()
        press("t")
        assert v.export_recipe()["current"]["limits"] is not None
        press("t")
        assert v.export_recipe()["current"]["limits"] is None
        press("b")
        assert v.artist.get_array().ndim == 3
    finally:
        v.disconnect()


def test_hdr_shading_and_rgb_display_without_new_observations(axes):
    scene, view = setup_scene()
    req = view.peak_depth("rho").render(viz.TransferFunction().constant(color="red"))
    v = viz.explore(scene, req)
    full = v.observe()
    v.show(ax=axes)
    with pytest.raises(ValueError):
        v.shade()
    v.show_field("rho_peak_depth")
    v.shade()
    np.testing.assert_allclose(v.artist.get_array(), viz.surface_rgb(full.image("rho_peak_depth")))
    v.show_rgb(white=2.0)
    assert v.rgb(white=2.0).max() > 1.0
    np.testing.assert_allclose(v.artist.get_array(), full.to_frame().to_rgb(white=2.0))
    restored = viz.replay(v.export_recipe(), source=scene)
    restored.show(ax=axes)
    np.testing.assert_allclose(restored.artist.get_array(), v.artist.get_array())
    v.show_field("T")
    assert v.artist.get_array().ndim == 2
    assert v.observe() is full
    v.disconnect()
    restored.disconnect()


def test_focus_field_home_and_annotations_survive_settings_round_trip():
    scene, view = setup_scene()
    v = viz.explore(scene, view, focus_field="T", preview_size=4)
    v.zoom(2)
    v.bookmark("spot", pixel=(2, 3), particle_ids=[np.uint64(2**64 - 1)])
    recipe = v.export_recipe()
    other = viz.replay(recipe, source=scene)
    assert other.focus_field == "T"
    assert other.preview().shape == (3, 4)
    b = other.restore("spot")
    assert b.particle_ids == (2**64 - 1,) and b.pixel == (2, 3)
    other.home()
    assert other.camera.to_dict() == view.camera.to_dict()


@pytest.mark.parametrize("mode", ["perspective", "panorama", "fisheye"])
def test_radial_focus_and_resize(mode):
    scene, view = setup_scene()
    args = ([0, 0, 0], [0, 0, 1])
    if mode == "perspective":
        cam = viz.Camera.perspective(*args, 75, 4, 9, near=0.1)
    else:
        cam = getattr(viz.Camera, mode)(*args, 4, 9, near=0.1)
    v = viz.explore(scene, replace(view, camera=cam), preview_size=4)
    v.rotate(12, -3)
    if mode == "panorama":
        with pytest.raises(ValueError):
            v.zoom(2)
    else:
        v.zoom(2)
    point = v.focus((5, 4), depth=0.5)
    np.testing.assert_allclose(v.camera.center, cam.center)
    np.testing.assert_allclose(v.camera.normal, point / 0.6, atol=1e-12)
    assert v.preview().shape == (4, 4)
    assert v.observe().image("T").shape == (9, 9)


def test_rejected_edits_do_not_change_recipe():
    scene, view = setup_scene()
    v = viz.explore(scene, view)
    v.record()
    v.rotate(30)
    v.stop()
    original = v.export_recipe()
    for edit in (
        lambda: v.show_field("UNKNOWN"),
        lambda: v.bookmark("bad", pixel=(-1, 1)),
        lambda: v.bookmark("bad", particle_ids=[True]),
        lambda: v.set_colormap("invalid_cmap"),
        lambda: v.set_colormap("inferno", scale="log", limits=(0, 1)),
    ):
        with pytest.raises(ValueError):
            edit()
        assert v.export_recipe() == original
    for key, value in [("field", "bad"), ("limits", [0, float("nan")]), ("shade", True)]:
        r = deepcopy(original)
        r["current"][key] = value
        with pytest.raises(ValueError):
            viz.replay(r, source=scene)
    r = deepcopy(original)
    r["events"][-1]["seconds"] = 0.0
    with pytest.raises(ValueError):
        viz.replay(r, source=scene)
    r = deepcopy(original)
    r["events"][0]["state"]["view"]["camera"]["resolution"] = [8, 10]
    with pytest.raises(ValueError):
        viz.replay(r, source=scene)


def test_database_owned_portable_scene(tmp_path):
    from test_database import write_snapshot
    from test_viz_database import plans

    from pynbodyext import Database

    sim = write_snapshot(tmp_path / "snap")
    camera = viz.Camera((6, 6, 6), (0, 0, 1), 12, 12, 5)
    request = viz.view(camera).integral()
    path = tmp_path / "db.sqlite"
    with Database(path) as db:
        ref = plans()[0].run(sim).save(db)
        v = viz.explore(ref, request, db=db, focus_field="values")
        recipe = v.export_recipe()
        expected = v.observe()
    with Database(path, read_only=True) as db:
        restored = viz.replay(recipe, db=db)
        np.testing.assert_allclose(restored.observe().image("values").data, expected.image("values").data)
    with Database(tmp_path / "other.sqlite") as other, pytest.raises(ValueError, match="another database"):
        viz.replay(recipe, db=other)


def test_interactive_exports_keep_their_original_module():
    from pynbodyext.viz import interactive

    for name in ("CameraLink", "Explorer", "explore", "link", "replay"):
        entry = getattr(viz, name)
        assert entry is getattr(interactive, name)
        assert entry.__module__ == "pynbodyext.viz.interactive"


def test_public_annotations_resolve():
    for f in (
        viz.replay,
        viz.link,
        viz.explore,
        viz.Explorer.preview,
        viz.Explorer.playback,
        viz.Explorer.export_recipe,
        viz.Explorer.bookmark,
    ):
        assert get_type_hints(f)


def test_zero_distance_hit_keeps_valid_direction():
    gas = viz.VoronoiVolume([[0, 0, 0]], rho=[1.0])
    camera = viz.Camera.perspective([0, 0, 0], [0, 0, 1], 60, 4, 7)
    v = viz.explore(gas, viz.view(camera).integral("rho"))
    _, end = camera.rays(4 * 7 + 3, 4 * 7 + 4)
    hit = v.focus((4, 3), method="first_surface", threshold=1.0)
    np.testing.assert_allclose(hit, camera.center)
    np.testing.assert_allclose(v.camera.normal, end[0] / 4)


def test_previews_cannot_write_through_to_science():
    scene, view = setup_scene()
    v = viz.explore(scene, view)
    with pytest.raises(ValueError):
        v.preview().data[0, 0] = 999
    np.testing.assert_allclose(v.observe().image("rho").data, 10)


def test_explorer_colorbar_and_field_units(axes):
    scene, view = setup_scene()
    v = viz.explore(scene, view)
    v.show(ax=axes, colorbar=True)
    v.show_field("T")
    v.set_colormap("magma", scale="log", limits=(1.0, 20.0))
    bar = v.artist.colorbar
    assert "K" in bar.ax.get_ylabel()
    assert axes.get_title().startswith("T · full")
    assert bar.norm is v.artist.norm
    assert bar.ax.get_ylim() == pytest.approx((1, 20))
    v.show(ax=axes, colorbar=True)
    assert len(axes.figure.axes) == 2 and len(axes.images) == 1
    v.disconnect()


def test_extreme_path_weights_preserve_depth(monkeypatch):
    from types import SimpleNamespace

    from pynbodyext.viz.interactive import _navigation

    scene, view = setup_scene()
    lengths = np.array([1e-320, 1e8])
    rho = np.array([1e308, lengths[0] * 1e308 / lengths[1]])
    ray = SimpleNamespace(samples={"rho": rho}, length=lengths, depth=lengths / 2)
    monkeypatch.setattr(_navigation, "ray_profile", lambda *a, **kw: ray)
    camera = _navigation.changed(view.camera, depth=1e8)
    v = viz.explore(scene, replace(view, camera=camera))
    np.testing.assert_allclose(v.focus((6, 4), method="weighted_depth"), [0.25, 0.25, -2.5e7])
