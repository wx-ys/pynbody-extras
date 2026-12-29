"""Render a projected model in the units and orientation of an existing image."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.imaging.image import ImageData

from ._data import _field, interpretation
from ._grid import Grid
from ._model import components, geometry
from ._units import Calibration

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ._model import Model
    from ._profiles import Profile


def render(
    image: ImageData,
    model: Model,
    *,
    psf: Any = None,
    psf_oversample: int = 1,
    background: Any = 0,
    surface_brightness: bool | None = None,
    order: int = 2,
    profiles: Mapping[str, Profile] | None = None,
) -> ImageData:
    """Integrate projected components and convolve them on an image footprint.

    Parameters
    ----------
    image : ImageData
        Detector template. Only geometry and metadata are used.
    model : mapping or str
        Names and component specifications. The flux of each component defaults
        to one. Omitted centres use the detector midpoint.
    psf : array, optional
        Nonnegative odd kernel, centred on its middle element.
    psf_oversample : int, optional
        Samples per detector pixel along each kernel axis. Supply the actual
        fine PSF for factors above one. Fine fluxes sum after convolution.
    background : scalar or map, optional
        Add a detector background in image units after convolution.
    surface_brightness : bool, optional
        Return the average per squared x-axis unit. Inferred for labelled
        mass surface density and otherwise defaults to pixel sums.
    order : int, optional
        Gauss order per dimension away from the automatically refined core.
    profiles : mapping, optional
        Additional named Profile objects.

    Returns
    -------
    ImageData
        Model in input row and column order. The footprint can lose flux.

    Notes
    -----
    Use common x-axis units for both coordinates and all sizes. Position
    angles in degrees increase from positive x towards positive y. Sample the
    entire PSF support beyond the detector before cropping.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import render
    >>> im = render(ImageData(np.zeros((11, 11))), {"star": {"profile": "point", "flux": 7}})
    >>> assert im.data[5, 5] == 7
    """
    if not isinstance(image, ImageData):
        raise TypeError("Provide an ImageData template.")
    _, surface_brightness = interpretation((image,), "auto", surface_brightness)
    grid = Grid.prepare(image, psf, order, surface_brightness, psf_oversample)
    parts, limits = components(model, grid, Calibration({"": image}, surface_brightness), profiles)
    params = {key: v[0] for key, v in limits.items()}
    values = _field(background, image, "background").copy()
    if not np.all(np.isfinite(values)):
        raise ValueError("The known background must be finite.")
    for part in parts:
        values += params[part.name + ".flux"] * grid.observe(part.template(grid, geometry(part, params)))
    settings = {"order": order, "surface_brightness": surface_brightness}
    if grid.psf_oversample > 1:
        settings["psf_oversample"] = grid.psf_oversample
    return image._derived(values, "photometric_model", settings)
