"""Contract for named image layouts and independent colour-bar axes."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import LogNorm

from pynbodyext import viz
from pynbodyext.plot.panels import draw


@pytest.fixture(autouse=True)
def cleanup():
    before = set(plt.get_fignums())
    yield
    for number in set(plt.get_fignums()) - before:
        plt.close(number)


@pytest.fixture
def maps():
    return {
        "a": viz.ImageData([[1.0, 2.0], [3.0, 4.0]], units="km s^-1"),
        "b": viz.ImageData([[2000.0, 5000.0], [3000.0, 4000.0]], units="m s^-1"),
    }


def test_observation_mosaic_keeps_camera_and_one_bar_without_retracing(monkeypatch):
    values = np.arange(32).reshape(4, 4, 2) + 1.0
    gas = viz.grid(values, edges=(np.arange(5), np.arange(5), np.arange(3)), units="K")
    camera = viz.Camera((2, 2, 1), (0, 0, 1), 4, 2, (4, 4))
    obs = viz.scene(gas).observe(viz.view(camera).mean(name="T"))

    def no_rays(*args, **kwargs):
        pytest.fail("Panel layout may not measure the source again.")

    monkeypatch.setattr(viz.Camera, "rays", no_rays)
    kw = {"width_ratios": [2, 1], "height_ratios": [1, 1, 0.07]}
    grid = viz.panels(
        obs,
        fields={"main": "T", "A": "T", "B": "T"},
        mosaic=[["main", "A"], ["main", "B"], ["bar", "bar"]],
        gridspec_kw=kw,
        figsize=(9, 7),
        shared=True,
        cbar_axes={"B": "bar"},
    )
    grid["A"].ax.set_xlim(-1, 1)
    grid["main"].scalebar("1 kpc")
    grid.figure.canvas.draw()
    assert grid["A"].camera.to_dict() == camera.to_dict()
    assert grid["main"].image is grid["A"].image is grid["B"].image
    assert grid["main"].ax.get_xlim() == (-2, 2)
    assert grid["A"].ax.get_xlim() == (-1, 1)
    assert set(grid.axes) == set(grid.colorbars) == {"main", "A", "B"}
    assert len(grid.figure.axes) == 4
    main = grid.axes["main"].get_subplotspec()
    assert main.rowspan == range(2) and main.colspan == range(1)
    assert main.get_gridspec().get_width_ratios() == [2, 1]
    assert main.get_gridspec().get_height_ratios() == [1, 1, 0.07]
    bar = grid.colorbars["B"]
    assert bar is grid.colorbars["A"] is grid.colorbars["main"]
    assert bar.mappable is grid["main"].artist
    assert bar.ax.get_subplotspec().colspan == range(2)
    assert bar.orientation == "horizontal" and bar.ax.get_xlabel() == "K"
    assert bar.ax not in grid.axes.values()
    with pytest.raises(ValueError, match="separate"):
        grid.link_ray(gas, field="values", ax=bar.ax)


def test_two_groups_named_bars_empty_cell_and_text_mosaic(maps):
    grid = draw(
        maps,
        fields={"A": "a", "B": "b", "C": "b"},
        mosaic="ABx;C.y",
        gridspec_kw={"width_ratios": [1, 1, 0.06]},
        scale_groups=[("A", "B")],
        styles={"B": {"norm": "log"}},
        cbar_axes={"A": "x", "C": "y"},
    )
    grid.figure.canvas.draw()
    assert len(grid.figure.axes) == 5
    a, b, c = (grid.colorbars[key] for key in "ABC")
    assert a is b and a is not c
    assert a.ax.get_ylabel() == "km s^-1" and c.ax.get_ylabel() == "m s^-1"
    assert a.orientation == c.orientation == "vertical"
    assert isinstance(b.norm, LogNorm) and b.norm is grid["B"].artist.norm
    assert a.mappable.get_clim() == (1.0, 5.0)
    assert maps["b"].data.max() == 5000


def test_left_large_example_aligns_square_panels_and_spanning_bar():
    from examples.panel_mosaic import plot

    gas = viz.grid(
        np.ones((4, 4, 1)), edges=(np.linspace(-12, 12, 5), np.linspace(-12, 12, 5), [-1, 1]), units="Msol kpc^-3"
    )
    cam = viz.Camera((0, 0, 0), (0, 0, 1), 24, 2, 24)
    obs = viz.scene(gas).observe(viz.view(cam).integral(name="density"))
    grid = plot(obs)
    grid.figure.canvas.draw()
    left, upper, lower = (grid[key].ax.get_window_extent() for key in ("main", "A", "B"))
    bar = grid.colorbars["main"].ax.get_window_extent()
    for box in (left, upper, lower):
        assert box.width == pytest.approx(box.height)
    assert left.y0 == pytest.approx(lower.y0)
    assert left.y1 == pytest.approx(upper.y1)
    assert left.x0 == pytest.approx(bar.x0)
    assert upper.x1 == pytest.approx(bar.x1)
    assert bar.y1 < left.y0 and left.x1 < upper.x0 and lower.y1 < upper.y0


def test_regular_gridspec_manual_margins_and_native_bar(maps):
    kw = {"width_ratios": (3, 1), "wspace": 0.17, "left": 0.15, "right": 0.85}
    before = kw.copy()
    grid = draw(maps, ncols=2, gridspec_kw=kw, colorbar=False)
    grid.figure.canvas.draw()
    assert kw == before
    spec = grid["a"].ax.get_gridspec()
    assert spec.get_width_ratios() == (3, 1)
    assert spec.wspace == 0.17
    assert grid["a"].ax.get_position(original=True).x0 == pytest.approx(0.15)
    assert grid["b"].ax.get_position(original=True).x1 == pytest.approx(0.85)

    fig, (left, right, cax) = plt.subplots(1, 3, width_ratios=(1, 1, 0.08))
    left.set(xlim=(2, 0), xlabel="detector", title="Original")
    axes = {"a": left, "b": right}
    bar_axes = {"b": cax}
    result = viz.panels(maps, axes=axes, cbar_axes=bar_axes, shared=True)
    fig.canvas.draw()
    assert result.axes == axes and bar_axes == {"b": cax}
    assert result.colorbars["a"].ax is cax
    assert result.colorbars["b"].mappable is result["a"].artist
    assert left.get_xlim() == (2, 0) and left.get_xlabel() == "detector" and left.get_title() == "Original"
    assert len(fig.axes) == 3


def test_caller_mosaic_keeps_mapping_and_unassigned_bar_is_automatic(maps):
    fig, axes = plt.subplot_mosaic("ab;xx", height_ratios=(1, 0.08))
    grid = draw(maps, axes=axes, cbar_axes={"a": "x"})
    fig.canvas.draw()
    assert set(axes) == {"a", "b", "x"} and set(grid.axes) == {"a", "b"}
    assert grid.colorbars["a"].ax is axes["x"]
    assert grid.colorbars["b"].ax not in axes.values()


def test_native_divider_bar_uses_the_located_slot_size(maps):
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    fig, ax = plt.subplots(figsize=(8, 5))
    side = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.02)
    grid = draw(maps, fields=["a"], axes={"a": ax}, cbar_axes={"a": side})
    fig.canvas.draw()
    assert side.bbox.width < side.bbox.height
    assert grid.colorbars["a"].orientation == "vertical"
    assert side.get_ylabel() == "km s^-1"


@pytest.mark.parametrize(
    "options",
    [
        {"mosaic": "ab", "ncols": 2},
        {"mosaic": "ab", "cbar_axes": {"a": "missing"}},
        {"mosaic": "ax"},
        {"mosaic": "abx"},
        {"mosaic": "ab", "cbar_axes": {"b": "a"}},
        {"mosaic": "abx", "cbar_axes": {"a": "x", "b": "x"}},
        {"mosaic": "abx", "cbar_axes": {"unknown": "x"}},
        {"mosaic": "abx", "cbar_axes": {"a": "x"}, "colorbar": False},
        {"mosaic": "abxy", "cbar_axes": {"a": "x", "b": "y"}, "shared": True},
        {"mosaic": "aa;ab"},
        {"mosaic": [["a", "b"], ["", "."]]},
        {"mosaic": [["a", "b"], ["a"]]},
        {"cbar_axes": {"a": "missing"}},
        {"mosaic": "ab", "gridspec_kw": {"width_ratios": [1]}},
        {"gridspec_kw": {"width_ratios": [0, 1]}},
        {"gridspec_kw": {"width_ratios": [np.nan, 1]}},
        {"gridspec_kw": {"height_ratios": [-1]}},
    ],
)
def test_invalid_automatic_layout_leaves_no_figures(maps, options):
    before = plt.get_fignums()
    with pytest.raises(ValueError):
        draw(maps, **options)
    assert plt.get_fignums() == before


def test_invalid_native_layout_never_draws(maps):
    fig, (left, right, bar) = plt.subplots(1, 3)
    other, foreign = plt.subplots()
    linked = fig.add_axes((0.1, 0.1, 0.8, 0.05), sharex=left)
    for options in (
        {"mosaic": "ab"},
        {"gridspec_kw": {}},
        {"cbar_axes": {"a": left}},
        {"cbar_axes": {"a": linked}},
        {"cbar_axes": {"a": foreign}},
        {"cbar_axes": {"a": bar, "b": bar}},
        {"cbar_axes": {"missing": bar}},
        {"cbar_axes": {"a": "missing"}},
    ):
        with pytest.raises(ValueError):
            draw(maps, axes={"a": left, "b": right}, **options)
        assert not any(ax.has_data() for ax in [*fig.axes, foreign])
        assert plt.fignum_exists(fig.number) and plt.fignum_exists(other.number)
