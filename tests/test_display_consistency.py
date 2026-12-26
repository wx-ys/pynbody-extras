"""Colour mapping, artist identity and axes ownership."""

import gc
import weakref

import numpy as np
import pytest
from matplotlib.figure import Figure

from pynbodyext.plot.image import ImageData, MapStyle
from pynbodyext.plot.image.cmaps import as_norm, to_rgba
from pynbodyext.plot.image.compose import imshow_compose
from pynbodyext.plot.image.display import add_colorbar, draw_imshow


def test_colorbar_uses_source_identity_on_overlaid_maps():
    ax = Figure().subplots()
    data = np.arange(6.0).reshape(2, 3)
    source = ImageData(data)
    first = draw_imshow(source, ax=ax)
    draw_imshow(ImageData(data + 50), ax=ax)
    assert add_colorbar(source, ax=ax).mappable is first
    assert add_colorbar(ImageData(data + 100), ax=ax).mappable.get_clim() == (100, 105)


def test_explicit_colorbar_label_overrides_the_image_label():
    ax = Figure().subplots()
    draw_imshow(ImageData([[1]], label="rho"), ax=ax, colorbar=True, colorbar_kwargs={"label": "Flux"})
    assert ax.figure.axes[-1].get_ylabel() == "Flux"


def test_colorbar_divider_does_not_keep_figures_alive():
    def draw():
        fig = Figure()
        draw_imshow(ImageData([[1]]), ax=fig.subplots(), colorbar=True)
        return weakref.ref(fig)

    ref = draw()
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("norm,values", [("linear", [np.nan, np.inf, 1, 10]), ("log", [-1, 0, 1, 10])])
@pytest.mark.parametrize("alpha", [None, 0.5])
def test_explicit_norm_masks_bad_pixels(norm, values, alpha):
    rgba = to_rgba([values], norm=norm, alpha=alpha)
    np.testing.assert_array_equal(rgba[0, :2, 3], 0)
    np.testing.assert_array_equal(rgba[0, 2:, 3], alpha or 1)
    assert not np.array_equal(rgba[0, 2], rgba[0, 3])


def test_named_symlog_has_a_linear_centre():
    norm = as_norm("symlog")
    assert norm.linthresh > 0
    np.testing.assert_allclose(norm([-2, 0, 2]), [0, 0.5, 1])


def test_constant_stretched_image_matches_its_colorbar():
    ax = Figure().subplots()
    data = np.ones((2, 3))
    style = MapStyle(stretch="sqrt", cmap="viridis")
    image = imshow_compose(data, np.arange(6.0).reshape(2, 3), mask=data, style1=style, ax=ax)
    bar = ax.figure.axes[1]._colorbar
    np.testing.assert_allclose(image.get_array()[0, 0], bar.mappable.to_rgba(1))
