"""Flux statistics on a segmented image with physical pixel geometry."""

import numpy as np
import pytest
from pynbody import units

from pynbodyext.imaging.image.morphology import MorphologyOps, gini, m20
from pynbodyext.plot.image import ImageData, resolve_type_hints


@pytest.mark.parametrize("dtype", [int, float])
def test_missing_bright_source_stays_missing_across_image_adapters(dtype):
    from pynbodyext import viz
    from pynbodyext.imaging.image import as_image, gaussian_smooth

    raw = np.ma.array([[1, 1], [1, 100]], mask=[[0, 0], [0, 1]], dtype=dtype)
    expected = [[1, 1], [1, np.nan]]
    plane = viz.image(raw)
    for image in (plane, ImageData(raw), as_image(raw), plane.with_data(raw)):
        np.testing.assert_array_equal(image.data, expected)
        assert image.gini() == image.m20() == 0
    assert gini(raw) == m20(raw) == 0
    np.testing.assert_array_equal(gaussian_smooth(raw, sigma=0), expected)
    # A segmentation selects True, while a NumPy mask hides True.
    selected = np.ma.array(np.ones((2, 2), dtype=bool), mask=raw.mask)
    assert gini(raw.data, mask=selected) == 0
    np.testing.assert_array_equal(viz.image(raw.data).smooth(sigma=0, mask=selected).data, expected)
    assert raw.data[1, 1] == 100 and raw.mask[1, 1]


def test_m20_uses_the_image_epoch_for_mixed_axes():
    data = np.array([[2, 12], [8, 0]])
    mixed = ImageData(data, x_units="kpc", y_units="kpc a h^-1", conversion_context={"a": 0.4, "h": 0.8})
    physical = ImageData(data, extent=(0, 2, 0, 1), x_units="kpc", y_units="kpc")
    assert mixed.m20() == pytest.approx(physical.m20())
    assert mixed.m20() != pytest.approx(m20(data))


@pytest.mark.parametrize("scale, unit", [(1, "pc"), (1e-3, "kpc"), (1e-6, "Mpc")])
def test_uneven_pixels_do_not_become_uniform_after_unit_conversion(scale, unit):
    x = np.array([0, 0.001, 0.005]) * scale
    y = np.array([0, 0.001, 0.002]) * scale
    image = ImageData(np.ones((2, 2)), x_edges=x, y_edges=y, x_units=unit, y_units=unit)
    assert image.y_uniform and not image.x_uniform
    with pytest.raises(ValueError, match="uniform"):
        _ = image.pixel_size
    with pytest.raises(ValueError, match="uniform"):
        image.psf(fwhm="0.001 pc")


def test_gini_uses_absolute_flux_and_finite_sample_normalization():
    assert gini([[1, -1], [1, -1]]) == pytest.approx(0)
    assert gini([[0, 0], [0, 5]]) == pytest.approx(1)
    assert gini([[1, 0], [0, -3]]) == pytest.approx(5 / 6)


def test_segmentation_includes_zeroes_and_excludes_nonfinite_pixels_without_mutation():
    image = ImageData(np.array([[1.0, 0, -100], [0, 3, np.nan]]))
    mask = ImageData(np.array([[True, True, False], [True, True, True]]))
    before = image.data.copy()
    view = image.process.morphology
    assert view.gini(mask=mask) == pytest.approx(5 / 6)
    # The two bright pixels are opposite corners. Their centroid is 3/4
    # of the way between them and the brighter one contributes 1/4 of Mtot.
    assert view.m20(mask=mask) == pytest.approx(np.log10(1 / 4))
    np.testing.assert_array_equal(image.data, before)
    assert image.ops == ()


def test_binned_flux_and_segmentation_share_the_image_orientation():
    import pynbody

    from pynbodyext.calculate import Bin1D

    sim = pynbody.new(dm=4)
    sim["pos"].units = "kpc"
    sim["pos"][:] = [[0.5, 0.5, 0], [2.5, 0.5, 0], [2.5, 0.5, 0], [2.5, 0.5, 0]]
    x = Bin1D("x", vmin=0, vmax=3, nbins=3, alias="X", units="kpc")
    y = Bin1D("y", vmin=0, vmax=2, nbins=2, alias="Y", units="kpc")
    counts = (x @ y)(sim)["count"]
    assert gini(counts, mask=counts > 0) == pytest.approx(0.5)
    assert counts.image.process.morphology.m20(mask=counts > 0) == pytest.approx(np.log10(1 / 4))


@pytest.mark.parametrize(
    ("data", "bright"),
    [
        ([3, 2, 2, 2, 2, 2, 2], [0]),
        ([5] + [2] * 10, [0]),
        ([17, 12, 11, 10, 10, 10, 10, 10, 10], [0, 1]),
        ([5, 1, 5, 2], [0, 2]),
    ],
)
def test_m20_includes_the_crossing_pixel_and_every_flux_tie(data, bright):
    # Exactly 20%, crossing 20% partway through a pixel, and a tie.
    x = np.arange(len(data))
    flux = np.array(data)
    moment = flux * (x - np.average(x, weights=flux)) ** 2
    expected = np.log10(moment[bright].sum() / moment.sum())
    assert m20([data]) == pytest.approx(expected)
    assert m20([data[::-1]]) == pytest.approx(expected)


def test_equal_surface_brightness_on_uniform_fractional_bins_preserves_flux_ties():
    image = ImageData(np.ones((10, 10)), extent=(0, 1, 0, 1))
    assert m20(image, surface_brightness=True) == pytest.approx(0)


def test_reversed_display_axes_keep_pixel_areas_positive():
    image = ImageData(np.array([[1, 0], [0, 3]]), extent=(0, 2, 2, 0))
    assert m20(image, surface_brightness=True) == pytest.approx(m20(image))


def test_unit_conversion_uses_full_precision_of_axis_units():
    data = np.array([[2, 12], [8, 0]])
    scaled = ImageData(data, x_units=units.kpc, y_units=1.23456789 * units.kpc)
    explicit = ImageData(data, extent=(0, 2, 0, 2 * 1.23456789))
    assert m20(scaled) == pytest.approx(m20(explicit))


def test_surface_brightness_weights_uneven_bins_and_m20_uses_physical_coordinates():
    # The areas are 2, 6, 4, 12 kpc^2. The centroid relative to the
    # first pixel centre is (12/11, 12/11) kpc.
    image = ImageData(
        np.array([[1, 2], [2, 0]]), x_edges=[0, 1, 4], y_edges=[0, 2000, 6000], x_units="kpc", y_units="pc"
    )
    integrated = image.with_data(np.array([[2, 12], [8, 0]]))
    assert gini(image, surface_brightness=True) == pytest.approx(7 / 11)
    assert image.process.morphology.gini(surface_brightness=True) == pytest.approx(gini(integrated))
    expected = np.log10(122 / 341)
    assert m20(integrated) == pytest.approx(expected)
    assert image.process.morphology.m20(surface_brightness=True) == pytest.approx(expected)
    assert m20(image) != pytest.approx(expected)


def test_m20_distinguishes_a_central_peak_from_an_undefined_total_moment():
    assert m20([[1, 4, 1]]) == -np.inf
    with pytest.raises(ValueError, match="moment"):
        m20([[0, 4, 0]])
    with pytest.raises(ValueError, match="non-negative"):
        m20([[-1, 2]])
    with pytest.raises(ValueError, match="two"):
        gini([[1]])


@pytest.mark.parametrize("measure", [gini, m20])
def test_bad_segment_and_zero_total_raise(measure):
    with pytest.raises(ValueError, match="flux"):
        measure([[0, 0]])
    with pytest.raises(ValueError, match="flux"):
        measure([[1, 1]], mask=[[False, False]])
    with pytest.raises(ValueError, match="transposed"):
        measure(np.ones((2, 3)), mask=np.ones((3, 2)))
    with pytest.raises(TypeError, match="surface_brightness"):
        measure([[1, 2]], surface_brightness="False")


@pytest.mark.parametrize("y_units", [None, "K"])
def test_m20_refuses_incomparable_axes(y_units):
    image = ImageData(np.ones((2, 3)), x_units="kpc", y_units=y_units)
    with pytest.raises(ValueError, match="units"):
        image.process.morphology.m20()


@pytest.mark.parametrize("measure", [gini, m20, MorphologyOps.gini, MorphologyOps.m20])
def test_morphology_annotations_resolve(measure):
    assert resolve_type_hints(measure)["return"] is float
