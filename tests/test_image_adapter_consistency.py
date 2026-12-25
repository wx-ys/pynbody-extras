"""Check array metadata, registration precision and single-pass panel construction."""

import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.imaging.image import ImageData, as_image
from pynbodyext.plot import panels as plot
from pynbodyext.plot.panels.layout import select_fields
from pynbodyext.properties.observing.observables import gas_projection_image


@pytest.fixture(autouse=True)
def close_figures():
    before = set(plt.get_fignums())
    yield
    for figure in set(plt.get_fignums()) - before:
        plt.close(figure)


@pytest.mark.parametrize("adapt", [ImageData, as_image, viz.image])
@pytest.mark.parametrize("masked", [False, True])
def test_whole_array_unit_and_mask_survive_scalar_conversion(adapt, masked):
    values = SimArray([[1, 2], [3, 4]], "Msol")
    if masked:
        values = np.ma.array(values, mask=[[False, False], [False, True]])
    image = adapt(values)
    assert image.units == pynbody.units.Msol
    assert image.isophote("2 Msol")["area"] == (2 if masked else 3)
    assert np.shares_memory(image.data, values) == (not masked and adapt is not viz.image)


@pytest.mark.parametrize("adapt", [ImageData, as_image, viz.image])
def test_per_pixel_units_cannot_be_dropped(adapt):
    with pytest.raises(ValueError, match="whole array"):
        adapt([[SimArray(1.0, "Msol"), SimArray(1.0, "kg")]])


@pytest.mark.parametrize("masked", [False, True])
def test_projected_fields_preserve_context_and_transpose_only_once(masked):
    snapshot = pynbody.new(gas=1)
    snapshot.properties.update(a=0.5, h=0.5)
    mass = SimArray([[1, 2, 3], [4, 5, 6]], "Msol h^-1")
    mass.sim = snapshot
    if masked:
        mass = np.ma.array(mass, mask=np.asarray(mass) == 6)
    edges = (SimArray([0, 1, 2], "kpc"), SimArray([0, 1, 2, 3], "kpc"))
    result = {"axes": ("x", "y"), "edges": edges}
    direct = viz.image(mass, **result)
    projected = gas_projection_image(dict(result, mass=mass), "mass")
    for image in (direct, projected, as_image(mass), ImageData(mass)):
        assert image.conversion_context["h"] == 0.5
        assert image.isophote("4 Msol")["area"] == (4 if masked else 5)
    assert projected.shape == (3, 2)
    np.testing.assert_array_equal(projected.data, direct.data)
    assert projected.x_units == projected.y_units == pynbody.units.kpc


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_display_conversions_do_not_drop_large_finite_masses(dtype):
    a = ImageData(np.array([[1.0, 2.0]], dtype=dtype), units="kg")
    b = ImageData(np.array([[1e10, 2e10]], dtype=dtype), units="Msol")
    expected = np.asarray(b.data, dtype=float) * pynbody.units.Msol.ratio("kg")
    maps = {"a": a, "b": b}
    with np.errstate(over="raise"):
        assert viz.color_limits(a, b, percentiles=(0, 100)) == pytest.approx((1, expected.max()))
        for grid in (viz.panels(maps, shared=True), viz.partition(maps, regions=["ab"], shared=True)):
            np.testing.assert_allclose(grid["b"].image.data, expected)
            assert grid["b"].artist.norm is grid["a"].artist.norm
            assert grid["b"].artist.norm.vmax == pytest.approx(expected.max())
            _, y = grid["a"]._components("a", "b", None)
            np.testing.assert_allclose(y, expected)
    assert b.units == "Msol" and b.data.dtype == dtype


@pytest.mark.parametrize("adapt", [ImageData, viz.image])
def test_explicit_pixel_and_axis_units_convert_at_import(adapt):
    data = SimArray([[1000.0, 2000.0]], "pc")
    edges = SimArray([0.0, 1000.0, 2000.0], "pc")
    y = SimArray([0.0, 1.0], "kpc")
    image = adapt(data, units="kpc", x_edges=edges, x_units="kpc", y_edges=y)
    np.testing.assert_allclose(image.data, [[1.0, 2.0]])
    np.testing.assert_allclose(image.x_edges, [0.0, 1.0, 2.0])
    assert image.y_units == pynbody.units.kpc
    assert data[0, 0] == 1000 and edges[1] == 1000
    with pytest.raises(ValueError, match="masked"):
        adapt(data, x_edges=np.ma.array(edges, mask=[False, True, False]), y_edges=y)


def test_display_rejects_real_overflow_instead_of_fitting_the_remaining_pixels():
    a = ImageData([[1.0, 2.0]], units="kg")
    b = ImageData([[1e300, 2e300]], units="Msol")
    with pytest.raises(ValueError, match="overflow"):
        viz.color_limits(a, b)
    with pytest.raises(ValueError, match="overflow"):
        viz.panels({"a": a, "b": b}, shared=True)


@pytest.mark.parametrize("adapt", [ImageData, viz.image])
def test_explicit_units_must_not_hide_overflow_but_may_hide_missing_samples(adapt):
    values = SimArray([[1.0, 1e300]], "Msol")
    with pytest.raises(ValueError, match="overflow"):
        adapt(values, units="kg")
    masked = adapt(np.ma.array(values, mask=[[False, True]]), units="kg")
    assert np.isnan(masked.data[0, 1])
    assert masked.data[0, 0] == pytest.approx(pynbody.units.Msol.ratio("kg"))


@pytest.mark.parametrize("adapt", [ImageData, viz.image])
def test_explicit_context_completes_an_offline_conversion_and_cannot_relabel_a_live_epoch(adapt):
    mass = SimArray([[1.0]], "Msol h^-1")
    image = adapt(mass, units="Msol", conversion_context={"h": 0.5})
    assert image.data[0, 0] == 2
    snapshot = pynbody.new(gas=1)
    snapshot.properties.update(a=0.5, h=0.8)
    mass.sim = snapshot
    with pytest.raises(ValueError, match="context"):
        adapt(mass, conversion_context={"h": 0.5})


@pytest.mark.parametrize("kind", ["panels", "partition"])
def test_camera_panels_select_and_assemble_once(kind):
    images = {"T": viz.image([[1.0, 2.0]])}
    fields = {"left": "T", "right": "T"}
    names = {
        select_fields.__code__: "selection",
        plot.Panel.__init__.__code__: "panel",
        viz.Panel.__init__.__code__: "panel",
        plot.Partition.__init__.__code__: "container",
        plot.PanelGrid.__init__.__code__: "container",
        viz.PanelGrid.__init__.__code__: "container",
    }
    calls = Counter()

    def count(frame, event, arg):
        if event == "call" and frame.f_code in names:
            calls[names[frame.f_code]] += 1

    previous = sys.getprofile()
    try:
        sys.setprofile(count)
        if kind == "panels":
            grid = viz.panels(images, fields=fields, colorbar=False)
        else:
            grid = viz.partition(images, fields=fields, regions=[["left", "right"]])
    finally:
        sys.setprofile(previous)
    assert calls == {"selection": 1, "panel": 2, "container": 1}
    assert all(isinstance(grid[k], viz.Panel) for k in fields)
    assert grid["left"].artist is not grid["right"].artist
