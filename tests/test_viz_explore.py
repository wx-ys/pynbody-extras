"""Interactive previews, scientific measurements and portable camera choices."""

import json
import os
import subprocess
import sys

import matplotlib
import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from pynbody.array import SimArray

from pynbodyext import viz

matplotlib.use("Agg")


def test_explorer_script_starts_without_utf8_environment(tmp_path):
    # Exercise startup in a fresh interpreter. Pytest has already imported pynbody.
    env = dict(os.environ, MPLBACKEND="Agg", LC_ALL="C", PYTHONCOERCECLOCALE="0")
    env.pop("PYTHONUTF8", None)
    cmd = [sys.executable, "-X", "utf8=0", "examples/viz_explore.py"]
    output = tmp_path / "disc view.png"
    recipe = tmp_path / "saved pose.json"
    subprocess.run(
        [*cmd, "--resolution", "17", "--output", output, "--recipe", recipe], env=env, check=True, timeout=90
    )
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert json.loads(recipe.read_text(encoding="utf-8"))["home"]["resolution"] == [17, 17]
    invalid = subprocess.run([*cmd, "--resolution", "bad"], env=env, timeout=60, capture_output=True, check=False)
    assert invalid.returncode == 2 and b"--resolution" in invalid.stderr


def setup_scene(res=(12, 8)):
    x, y, z = np.indices((6, 4, 4))
    grid = viz.grid(
        {"rho": 1.0 + z, "T": 2.0 + x + 2 * y + z},
        axes=("x", "y", "z"),
        edges=(np.arange(7) - 3, np.arange(5) - 2, np.arange(5) - 2),
        units={"rho": "Msol kpc^-3", "T": "K"},
    )
    camera = viz.Camera((0, 0, 0), (0, 0, 1), (6, 4), 4, res)
    return viz.scene(grid), viz.view(camera).integral("rho").mean("T", weight="rho", name="T")


def test_bivariate_registration_and_palette():
    from matplotlib.figure import Figure

    a = viz.ImageData(
        np.array([[0, 1.0, 10.0], [1.0, 1.0, 10.0]]),
        units="K",
        label="gas",
        x_edges=[0, 1, 2, 4],
        y_edges=[0, 1, 2],
        x_units="kpc",
        y_units="kpc",
    )
    b = viz.ImageData(
        np.array([[1.0, 0.0, 0.0], [1.0, np.nan, 1.0]]),
        units="km s^-1",
        label="v",
        x_edges=[0, 1000, 2000, 4000],
        y_edges=[0, 1000, 2000],
        x_units="pc",
        y_units="pc",
    )
    table = np.array([[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [0, 0, 1]]])
    pair = viz.bivariate(a, b, cmap=table, xscale="log", percentiles=(0, 100))
    rgba = pair.rgba
    assert rgba.shape == (2, 3, 4)
    np.testing.assert_array_equal(rgba[..., 3], [[0, 1, 1], [1, 0, 1]])
    np.testing.assert_allclose(rgba[1, 0, :3], table[1, 0])
    np.testing.assert_allclose(rgba[0, 2, :3], table[0, 1])
    fig = Figure()
    image, key = fig.subplots(1, 2)
    pair.display(ax=image, legend_ax=key)
    assert "K" in key.get_xlabel() and "km" in key.get_ylabel()
    assert key.get_xscale() == "log"
    assert image.get_xlim() == pytest.approx((0, 4))
    with pytest.raises(ValueError, match="edges"):
        viz.bivariate(a, viz.ImageData(np.ones((2, 3))))
    assert b.data[1, 0] == 1.0


def test_shared_limits_and_invalid_values():
    a = viz.ImageData([[-2.0, 0.0, 3.0, np.nan]], units="km s^-1")
    b = viz.ImageData([[5000.0]], units="m s^-1")
    assert viz.color_limits(a, b, scale="symmetric", percentiles=(0, 100)) == pytest.approx((-5, 5))
    assert viz.color_limits(a, b, scale="log", percentiles=(0, 100)) == pytest.approx((3, 5))
    lo, hi = viz.color_limits(b, scale="log")
    assert 0 < lo < 5000 < hi
    with pytest.raises(ValueError):
        viz.color_limits(a, scale="log", percentiles=(80, 50))
    with pytest.raises(ValueError):
        viz.color_limits(a, viz.ImageData([[2.0]], units="K"))
    with pytest.raises(ValueError):
        viz.bivariate(a, a, cmap=np.zeros((1, 1, 3)))
    assert np.isfinite(viz.bivariate(a, a, yscale="symmetric").rgba).all()


def test_preview_and_idle_recompute_only_when_needed(monkeypatch):
    import matplotlib.pyplot as plt

    scene, view = setup_scene()
    calls = []
    observe = viz.Scene.observe

    def count(self, request, **kwargs):
        calls.append(request.camera.resolution)
        return observe(self, request, **kwargs)

    monkeypatch.setattr(viz.Scene, "observe", count)
    viewer = viz.explore(scene, view, preview_size=6)
    assert not calls
    fig, ax = plt.subplots()
    try:
        viewer.show(ax=ax)
        assert calls == [(6, 4)]
        assert viewer.preview().shape == (4, 6)
        viewer.show_field("T")
        viewer.set_colormap("magma", limits=(1, 18))
        assert calls == [(6, 4)]
        assert viewer.artist.get_clim() == (1, 18)
        viewer.rotate(90, 0)
        np.testing.assert_allclose(viewer.camera.normal, [1, 0, 0], atol=1e-14)
        before = len(calls)
        viewer.refine()
        assert calls[before:] == [(12, 8)]
        expected = viewer.observe()
        viewer.set_colormap("viridis")
        assert viewer.observe() is expected
        assert expected.image("T").shape == (8, 12)
        assert view.camera.normal.tolist() == [0, 0, 1]
        assert len(ax.images) == 1
        viewer.home()
        assert viewer.camera.to_dict() == view.camera.to_dict()
        fig.canvas.draw()

        def scroll():
            ex, ey = ax.transData.transform((0, 0))
            e = MouseEvent("scroll_event", fig.canvas, ex, ey, step=1)
            fig.canvas.callbacks.process("scroll_event", e)

        scroll()
        changed = viewer.camera.to_dict()
        assert changed["width"][0] < 6
        viewer.disconnect()
        scroll()
        assert viewer.camera.to_dict() == changed
    finally:
        plt.close(fig)


def test_focus_uses_full_resolution_and_physical_depth():
    scene, view = setup_scene()
    v = viz.explore(scene, view, preview_size=3)
    np.testing.assert_allclose(v.inspect((6, 4), field="rho").depth, [0.5, 1.5, 2.5, 3.5])
    np.testing.assert_allclose(v.focus((6, 4)), [0.25, 0.25, 1.5])
    v.home()
    np.testing.assert_allclose(v.focus((6, 4), method="weighted_depth"), [0.25, 0.25, 0.5])
    v.home()
    np.testing.assert_allclose(v.focus((6, 4), method="first_surface", threshold="3 Msol kpc^-3"), [0.25, 0.25, 0])
    v.home()
    np.testing.assert_allclose(v.focus((6, 4), depth="1 kpc"), [0.25, 0.25, -1])
    v.center_on(SimArray([10000.0, 0, 0], "pc"))
    assert v.focus((6, 4)) is None
    np.testing.assert_allclose(v.camera.center, [10, 0, 0])
    v.pan("-1 kpc", 2)
    np.testing.assert_allclose(v.camera.center, [9, 2, 0])


def test_link_and_record_preserve_each_detector_and_field(tmp_path):
    scene, view = setup_scene()
    a = viz.explore(scene, view)
    b = viz.explore(scene, setup_scene((9, 7))[1], field="T")
    group = viz.link(a, b, sync=("orientation", "width"))
    a.record()
    a.bookmark("start")
    a.pan(1, 2)
    a.rotate(45, 10)
    a.zoom(2)
    a.show_field("T")
    a.set_colormap("inferno", scale="log", limits=(1, 20))
    a.bookmark("disc", particle_ids=[2**60 + 9])
    a.stop()
    np.testing.assert_allclose(a.camera.normal, b.camera.normal)
    np.testing.assert_allclose(b.camera.center, 0)
    assert b.camera.resolution == (9, 7) and b.field == "T"
    group.disconnect()
    b.rotate(10, 0)
    assert not np.allclose(a.camera.normal, b.camera.normal)
    path = tmp_path / "views.json"
    recipe = a.export_recipe(path)
    assert json.loads(path.read_text("utf8"))["bookmarks"]["disc"]["particle_ids"] == [2**60 + 9]
    c = viz.replay(path, source=scene)
    assert c.camera.to_dict() == a.camera.to_dict() and c.field == "T"
    assert c.camera_path(frames=9)[-1].to_dict() == a.camera.to_dict()
    np.testing.assert_allclose(c.observe().image("T").data, a.observe().image("T").data, equal_nan=True)
    c.restore("start")
    assert c.camera.to_dict() == view.camera.to_dict()
    assert c.field == "rho"
    c.restore("disc")
    assert c.field == "T"
    snapshots = [part.field for part in c.playback()]
    assert snapshots[0] == "rho" and snapshots[-1] == "T"
    with pytest.raises(ValueError):
        viz.replay(dict(recipe, version=19), source=scene)
    with pytest.raises(ValueError):
        viz.replay(recipe)


def test_input_guards_and_pinned_replay():
    scene, view = setup_scene()
    with pytest.raises(TypeError):
        viz.explore(scene.observe(view), view)
    for options in ({"preview_size": 0}, {"fps": np.nan}, {"field": "bad"}):
        with pytest.raises(ValueError):
            viz.explore(scene, view, **options)
    a = viz.explore(scene, view)
    for factor in (np.nan, 0, -1, True):
        with pytest.raises(ValueError):
            a.zoom(factor)
    from pynbodyext.calculate.store import RecordRef
    from pynbodyext.calculate.study.table import SavedResultRef

    ref = SavedResultRef("12450def-373f-46db-ae3c-ccb008e753f6", RecordRef(("snap",), "a" * 64, version_id="v1"))

    class DB:
        def fetch(self, saved):
            assert saved == ref
            return type("Result", (), {"value": scene.source})

    saved = viz.explore(ref, view, db=DB()).export_recipe()
    with pytest.raises(ValueError):
        viz.replay(saved, source=scene)
    copy = viz.replay(saved, db=DB())
    np.testing.assert_allclose(copy.observe().image("rho").data, 10.0)
