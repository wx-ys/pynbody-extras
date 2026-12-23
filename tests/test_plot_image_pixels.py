"""Display pixel edges consistently across image artists."""

import numpy as np


def test_edgeless_image_artists_pin_the_same_pixel_centres():
    from matplotlib import pyplot as plt

    from pynbodyext.plot.image import ImageData

    image = ImageData(np.tile(np.arange(4.0), (3, 1)))
    fig, axes = plt.subplots(1, 4)
    try:
        raster = image.display.draw(ax=axes[0])
        mesh = image.display.pcolormesh(ax=axes[1])
        contour = image.display.contour(ax=axes[0], levels=[1.5])
        composite = image.process.compose.imshow(image, ax=axes[2], colorbars=False)
        old = (-0.5, 3.5, -0.5, 2.5)
        manual = image.display.imshow(ax=axes[3], extent=old)
        np.testing.assert_allclose(raster.get_extent(), [0, 4, 0, 3])
        np.testing.assert_allclose(composite.get_extent(), raster.get_extent())
        np.testing.assert_allclose(mesh.get_coordinates()[0, :, 0], np.arange(5))
        np.testing.assert_allclose(mesh.get_coordinates()[:, 0, 1], np.arange(4))
        np.testing.assert_allclose(contour.allsegs[0][0][:, 0], 2)
        np.testing.assert_allclose(manual.get_extent(), old)
        assert image.extent is None
    finally:
        plt.close(fig)


def test_composite_retains_the_first_images_coordinates_unless_overridden():
    from matplotlib import pyplot as plt

    from pynbodyext.plot.image import ImageData, imshow_compose

    image = ImageData(np.arange(12.0).reshape(3, 4), extent=(-2, 2, 5, 8))
    fig, axes = plt.subplots(1, 3)
    try:
        override = (1, 5, -2, 1)
        first = image.process.compose.imshow(image, ax=axes[0], colorbars=False)
        changed = image.process.compose.imshow(image, ax=axes[1], extent=override, colorbars=False)
        bare = imshow_compose(image.data, image.data, ax=axes[2], colorbars=False)
        np.testing.assert_allclose(first.get_extent(), image.extent)
        np.testing.assert_allclose(changed.get_extent(), override)
        np.testing.assert_allclose(bare.get_extent(), (0, 4, 0, 3))
    finally:
        plt.close(fig)


def test_uneven_composite_defaults_to_pixel_coordinates():
    from matplotlib import pyplot as plt

    from pynbodyext.plot.image import ImageData

    image = ImageData(np.arange(6.0).reshape(2, 3), x_edges=[0, 1, 2, 8], y_edges=[0, 2, 4])
    fig, ax = plt.subplots()
    try:
        artist = image.process.compose.imshow(image, ax=ax, colorbars=False)
        np.testing.assert_allclose(artist.get_extent(), (0, 3, 0, 2))
    finally:
        plt.close(fig)
