"""One detector with separate, registered scalar maps and colour bars."""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import LogNorm

from pynbodyext import viz
from pynbodyext.plot import panels


@pytest.fixture(autouse=True)
def cleanup():
    before = set(plt.get_fignums())
    yield
    for number in set(plt.get_fignums()) - before:
        plt.close(number)


@pytest.fixture
def maps():
    data = np.arange(48, dtype=float).reshape(6, 8) + 1
    data.setflags(write=False)
    a = viz.ImageData(data, extent=(-4, 4, -3, 3), x_units="kpc", y_units="kpc", units="K")
    return {"a": a, "b": a.with_data(a.data * 2, units="m s^-1")}


def test_template_preserves_pixels_scales_and_native_viewport(maps):
    fig, ax = plt.subplots()
    ax.set(xlim=(3, -2), title="original", xlabel="sky")
    view = panels.partition(maps, regions=["aba", "bbb"], ax=ax, styles={"a": {"norm": "log"}})
    assert view.figure is fig and view.ax is ax
    assert ax.get_xlim() == (3, -2) and ax.get_title() == "original" and ax.get_xlabel() == "sky"
    assert view["a"].artist is view.artists["a"]
    assert view["a"].image is maps["a"]
    assert isinstance(view.artists["a"].norm, LogNorm)
    assert view.artists["a"].get_clim() == (1, 48)
    assert view.artists["b"].get_clim() == (2, 96)
    a = view.artists["a"].get_alpha()
    assert not a[:3].any()
    np.testing.assert_array_equal(a[-1], [1, 1, 1, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(a + view.artists["b"].get_alpha(), np.ones((6, 8)))
    np.testing.assert_array_equal(view.artists["a"].get_array(), maps["a"].data)
    view.labels(y="Y")
    assert view.ticks(direction="in") is ax
    assert view.text("t", at=(0, 0), coords="pixel").get_position() == (-3.5, -2.5)
    assert view.aperture("500 pc").radius == pytest.approx(0.5)
    assert view.box((-1, 1, -1, 1)).get_width() == 2
    assert view.scalebar("1 kpc").axes is ax
    fig.canvas.draw()


def test_pixel_labels_preserve_orientation_and_common_frame(maps):
    a = maps["a"]
    maps["b"] = viz.ImageData(a.data, extent=(-4000, 4000, -3000, 3000), x_units="pc", y_units="pc", units="K")
    ids = np.where(np.indices(a.shape)[0] > 2, "a", "b")
    ids[0, 0] = "a"
    view = viz.partition(maps, labels=ids, shared=True)
    assert isinstance(view, viz.Partition)
    assert view.artists["a"].norm is view.artists["b"].norm
    np.testing.assert_array_equal(view.artists["a"].get_alpha(), ids == "a")
    np.testing.assert_allclose(view.artists["b"].get_extent(), a.extent)
    bar = view.colorbar("b", bounds=(0.2, 0.2, 0.5, 0.04), extend="both", label="test")
    assert bar.mappable is view.artists["b"] and bar.ax.get_xlabel() == "test"
    assert bar.ax in view.ax.child_axes and bar.ax.xaxis.get_ticks_position() == "top"
    assert view.colorbars["b"] is bar and bar.extend == "both"
    detail = view.inset((-2, 2, -1, 1), bounds=(0.1, 0.6, 0.3, 0.3), indicator=True)
    assert detail.indicator is not None and len(detail.ax.images) == 2
    for key in maps:
        np.testing.assert_array_equal(detail.artists[key].get_alpha(), ids == key)
        assert detail.artists[key].norm is view.artists[key].norm
    view.figure.canvas.draw()


def test_camera_registration_and_repeated_fields(monkeypatch):
    values = np.arange(32).reshape(4, 4, 2) + 1.0
    gas = viz.grid(values, edges=(np.arange(5), np.arange(5), np.arange(3)), units="K")
    camera = viz.Camera((2, 2, 1), (0, 0, 1), 4, 2, (4, 4))
    obs = viz.scene(gas).observe(viz.view(camera).mean(name="T"))
    monkeypatch.setattr(viz.Camera, "rays", lambda *a, **kw: pytest.fail("retraced"))
    view = viz.partition(obs, fields={"top": "T", "bottom": "T"}, regions=[["top"], ["bottom"]])
    assert view["top"].camera.to_dict() == camera.to_dict()
    assert view["top"].image is view["bottom"].image
    np.testing.assert_allclose(view["bottom"].particles([[2, 2, 1]]).get_offsets(), [[0, 0]])
    with pytest.raises(ValueError):
        viz.partition(obs, camera=camera.subview((-1, 1, -1, 1), resolution=(4, 4)), regions=["T"])


def test_native_bars_and_panel_inset_bar(maps):
    fig, (ax, cax) = plt.subplots(1, 2)
    panel = viz.panels(maps, fields=["a"], axes={"a": ax}, colorbar=False)["a"]
    bar = panel.colorbar(cax=cax, location="left", ticks=[1, 20])
    assert bar.ax is cax and bar.mappable is panel.artist and bar.ax.get_ylabel() == "K"
    assert bar.ax.yaxis.get_ticks_position() == "left"
    inner = panel.colorbar(bounds=(0.1, 0.05, 0.6, 0.02), location="bottom")
    assert inner.ax in ax.child_axes and inner.mappable is panel.artist
    fig.canvas.draw()


def test_generic_bar_uses_native_artist_and_removes_invalid_inset():
    fig, ax = plt.subplots()
    artist = ax.imshow(np.arange(9).reshape(3, 3))
    with pytest.raises(ValueError):
        panels.colorbar(artist, bounds=(0.2, 0.2, 0.6, 0.05), extend="invalid")
    assert not ax.child_axes
    bar = panels.colorbar(artist, bounds=(0.93, 0.1, 0.03, 0.8), location="right")
    assert bar.mappable is artist and bar.orientation == "vertical"
    with pytest.raises(ValueError):
        panels.colorbar(artist, bounds=(0.2, 0.2, 0.6, 0.05), spacing="invalid")
    assert artist.colorbar is bar and ax.child_axes == [bar.ax]
    artist.set_clim(1, 6)
    fig.canvas.draw()
    assert (bar.vmin, bar.vmax) == (1, 6)


def test_pixel_label_colours_and_axes_order():
    # Direct Agg samples catch masks flipped by imshow or alpha blending.
    fig, ax = plt.subplots(figsize=(2, 2), dpi=100)
    maps = {k: viz.ImageData(np.ones((4, 4))) for k in "abcd"}
    styles = {
        k: {"cmap": name, "vmin": 0, "vmax": 1}
        for k, name in zip("abcd", ["Reds", "Blues", "Greens", "Greys"], strict=True)
    }
    view = panels.partition(maps, regions="ab;cd", ax=ax, styles=styles)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    for key, xy in zip("abcd", [(1, 3), (3, 3), (1, 1), (3, 1)], strict=True):
        x, y = ax.transData.transform(xy).astype(int)
        expected = np.array(view.artists[key].to_rgba(1.0)) * 255
        np.testing.assert_allclose(rgba[-1 - y, x], expected, atol=1)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"regions": []},
        {"regions": ["ax"]},
        {"regions": ["a"]},
        {"regions": ["ab", "a"]},
        {"regions": ["ab"], "labels": [["a", "b"]]},
        {"regions": ["aaaaaaaaab"]},
        {"regions": ["ab"], "shared": True},
        {"labels": np.full((6, 8), "c")},
        {"labels": np.full((8, 6), "a")},
        {"labels": np.ma.masked_all((6, 8), dtype=str)},
        {"regions": ["ab"], "styles": {"b": {"norm": "log", "vmin": -1}}},
    ],
)
def test_invalid_partition_does_not_draw(maps, options):
    _, ax = plt.subplots()
    with pytest.raises(ValueError):
        viz.partition(maps, ax=ax, **options)
    assert not ax.has_data()


def test_reject_misalignment_and_invalid_bar_axes(maps):
    fig, ax = plt.subplots()
    other, foreign = plt.subplots()
    shared = fig.add_axes((0.8, 0.3, 0.05, 0.4), sharey=ax)
    before = set(plt.get_fignums())
    b = maps["b"]
    for bad in (replace(b, x_edges=b.x_edges + 1, extent=None), replace(b, y_units="s")):
        with pytest.raises(ValueError):
            panels.partition({"a": maps["a"], "b": bad}, regions=["ab"])
    assert set(plt.get_fignums()) == before
    view = viz.partition(maps, regions=["ab"], ax=ax)
    for kw in (
        {},
        {"bounds": (0.1, 0.1, 0, 0.3)},
        {"bounds": (0.1, 0.1, 1, np.nan)},
        {"bounds": (0.1, 0.1, 0.3, 0.2), "cax": shared},
        {"cax": ax},
        {"cax": foreign},
        {"cax": shared},
        {"bounds": (0.1, 0.1, 0.3, 0.2), "location": "wrong"},
    ):
        with pytest.raises(ValueError):
            view.colorbar("a", **kw)
    assert not ax.child_axes and not view.colorbars and not foreign.has_data()
    cax = fig.add_axes((0.9, 0.1, 0.02, 0.4))
    view.colorbar("a", cax=cax, location="right")
    with pytest.raises(ValueError):
        view.colorbar("b", cax=cax)
    with pytest.raises(ValueError):
        view.colorbar("a", bounds=(0.1, 0.1, 0.2, 0.3))
    assert plt.fignum_exists(other.number)


def test_box_examples_use_one_registered_map_per_pixel():
    from examples import box_plot, partition_layouts

    maps, z, gyr = box_plot.synthetic(32)
    fig, v = box_plot.plot(maps, z, gyr)
    assert len(v.colorbars) == 4
    assert [int(v.artists[key].get_alpha().sum()) for key in "DGTB"] == [384, 256, 192, 192]
    page, views = partition_layouts.compare(maps)
    assert len(views) == 3
    for view in views:
        np.testing.assert_array_equal(sum(a.get_alpha() for a in view.artists.values()), np.ones((32, 32)))
    fig.canvas.draw()
    page.canvas.draw()


@pytest.mark.parametrize("style", [{"norm": "log", "vmin": 2, "vmax": 2}, {"vmin": np.nan}, {"vmax": np.inf}])
def test_invalid_second_layer_scale_leaves_native_axes_empty(maps, style):
    _, ax = plt.subplots()
    with pytest.raises(ValueError):
        viz.partition(maps, regions="ab", ax=ax, styles={"b": style})
    assert not ax.has_data()


def test_bar_and_image_axes_are_exclusive_across_views(maps):
    fig, (ax, other, cax) = plt.subplots(1, 3)
    first = viz.partition(maps, regions="ab", ax=ax)
    second = viz.partition(maps, regions="ba", ax=other)
    bar = first.colorbar("a", cax=cax)
    with pytest.raises(ValueError):
        second.colorbar("a", cax=cax)
    with pytest.raises(ValueError):
        second.colorbar("b", cax=ax)
    with pytest.raises(ValueError):
        second.inset((-1, 1, -1, 1), ax=bar.ax)
    with pytest.raises(ValueError):
        viz.partition(maps, regions="ab", ax=cax)
    linked = fig.add_axes((.2, .2, .3, .3), sharex=ax)
    with pytest.raises(ValueError):
        second.inset((-1, 1, -1, 1), ax=linked)
    assert ax.get_xlim() == (-4, 4)
    first.artists["a"].set_clim(2, 10)
    fig.canvas.draw()
    assert bar.ax.get_xlim() == (2, 10)
    assert not second.colorbars
