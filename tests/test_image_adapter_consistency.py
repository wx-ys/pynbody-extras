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
from pynbodyext.calculate import Bin1D
from pynbodyext.imaging.image import ImageData, as_image
from pynbodyext.plot import panels as plot
from pynbodyext.plot.image import MapStyle
from pynbodyext.plot.panels.layout import select_fields
from pynbodyext.properties.observing.observables import gas_projection_image
from pynbodyext.util.camera import Camera


@pytest.fixture(autouse=True)
def close_figures():
    before = set(plt.get_fignums())
    yield
    for figure in set(plt.get_fignums()) - before:
        plt.close(figure)


def test_binned_unit_overrides_convert_known_fields_and_label_unmarked_axes():
    sim = pynbody.new(dm=2)
    sim["pos"] = SimArray([[0.5, 0.5, 0.0], [1.5, 0.5, 0.0]], "kpc")
    sim["mass"] = SimArray([1.0, 2.0], "Msol")
    grid = (Bin1D("x", edges=[0, 1, 2], units="kpc") @ Bin1D("y", edges=[0, 1], units="kpc"))(sim)
    image = ImageData.from_bins(grid, "mass.sum", units="kg", x_units="pc", y_units="pc")
    np.testing.assert_allclose(image.data, np.array([[1.0, 2.0]]) * pynbody.units.Msol.ratio("kg"))
    np.testing.assert_allclose(image.x_edges, [0, 1000, 2000])
    np.testing.assert_allclose(image.y_edges, [0, 1000])
    np.testing.assert_array_equal(grid["mass.sum"].grid, [[1], [2]])
    for options in ({"units": "K"}, {"x_units": "Gyr"}):
        with pytest.raises(ValueError, match="Incompatible"):
            ImageData.from_bins_array(grid["mass.sum"], **options)
    assert ImageData.from_bins(grid, "count", units="objects").units == "objects"


@pytest.mark.parametrize("derive", [False, True])
def test_replacement_does_not_strip_unit_or_mask_from_individual_pixels(derive):
    image = ImageData([[0.0, 0.0]], units="Msol")
    for values in ([[SimArray(1.0, "Msol"), SimArray(1.0, "kg")]], [[1.0, np.ma.masked]]):
        with pytest.raises(ValueError, match="whole array"):
            if derive:
                image.process.smooth.derive(values, "source")
            else:
                image.with_data(values)


def test_isophote_promotes_unitful_threshold_before_scaling():
    mass = ImageData([[3e40]], units="kg")
    with np.errstate(over="raise"):
        assert mass.isophote(SimArray(np.float32(1e10), "Msol"))["area"] == 1


def test_inherited_detector_edges_are_converted_on_replacement():
    image = ImageData([[1, 2]], extent=(0, 2, 0, 1), x_units="kpc", y_units="kpc")
    for result in (image.with_data(image.data, x_units="pc"), image.process.smooth.derive(image.data, "copy", x_units="pc")):
        np.testing.assert_allclose(result.x_edges, [0, 1000, 2000])
        assert result.extent == pytest.approx((0, 2000, 0, 1))
    assert image.extent == (0, 2, 0, 1)
    with pytest.raises(ValueError, match="Incompatible"):
        image.with_data(image.data, y_units="K")


def test_full_range_normalization_preserves_finite_endpoints_wider_than_float64_span():
    image = ImageData([[-1e308, 0, 1e308]])
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(image.display.normalize(percentiles=(0, 100)).data, [[0, 0.5, 1]])


@pytest.mark.parametrize("values", [np.array([1, 2, np.inf, np.nan]), np.array([-3e38, 3e38], dtype=np.float32)])
def test_display_percentiles_share_finite_double_precision_samples(values):
    image = ImageData(values[None])
    levels = (25, 75)
    expected = np.percentile(values[np.isfinite(values)].astype(float), levels)
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(MapStyle(percentiles=levels).limits(values), expected)
        np.testing.assert_allclose(viz.color_limits(image, percentiles=levels), expected)
        np.testing.assert_allclose(image.display.normalize(percentiles=levels).data[0, :2], [0, 1])


@pytest.mark.parametrize("kind", ["panels", "partition"])
def test_repeated_conversion_and_camera_vectors_reuse_preparation(kind, monkeypatch):
    camera = Camera((0, 0, 0), (0, 0, 1), (2, 2), 2, (2, 2))
    image = viz.image([[1.0, 2.0], [3.0, 4.0]], units="kg", edges=camera.edges[::-1])
    options = {"fields": {"a": "m", "b": "m"}, "camera": camera, "shared": True, "unit": "Msol"}
    maps = {"m": image}
    grid = viz.panels(maps, **options) if kind == "panels" else viz.partition(maps, regions=["ab"], **options)
    assert grid["a"].image is grid["b"].image
    assert grid["a"].artist is not grid["b"].artist
    calls = []
    original = viz.Panel._image

    def lookup(self, value):
        calls.append(value)
        return original(self, value)

    monkeypatch.setattr(viz.Panel, "_image", lookup)
    grid["a"].vectors(image, image.with_data(image.data * 2), image.with_data(image.data * 3))
    assert len(calls) == 3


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
