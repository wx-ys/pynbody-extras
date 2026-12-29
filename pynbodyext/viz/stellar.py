"""Camera and panel adapters for measured stellar populations."""

from typing import Any

import numpy as np

from pynbodyext.analysis.stellar_maps import project_stars
from pynbodyext.calculate.bins.observations import Observation
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.extensions.postprocessors.stellar import StellarMaps
from pynbodyext.imaging.image import RGBImage

from .images import _select


def stellar_maps(source: Any, **options: Any) -> Observation | StellarMaps:
    """Compare stellar groups in one measured frame or bind a reusable map recipe.

    Parameters
    ----------
    source : StellarFeatures, StellarComponents or calculator
        Includes measured calculator results with the same record types.
    **options
        Select components, fields and view. Use soft=True for probabilistic
        component weights. Optional sim extends a measured sample to all stars
        in the given parent view. See the stellar maps guide for details.

    Returns
    -------
    Observation or StellarMaps
        Named scalar images, optional linear bands and budgets for mass and
        any measured light, or a postprocessor bound to a source calculator.

    Notes
    -----
    Choose view="face-on", "edge-on", an xyz normal or a Camera in the
    centred chart. Numeric width and depth use kpc. Resolution is (nx, ny).
    Fields include mass, surface_density, luminosity, velocity, dispersion,
    age, metallicity and effective_count. Set min_effective to mask
    undersampled means and dispersions after smoothing. Pass population
    columns in stellar row order, or as stored field names with sim. Use weight for
    mass or luminosity, sigma for Gaussian width in pixels and colors for
    linear RGB triples keyed by component.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> obs = viz.stellar_maps(result, components="total", fields="mass")
    >>> assert obs.image("total.mass").shape == (256, 256)
    """
    value = _select(source, None)
    if isinstance(value, CalculatorBase):
        return StellarMaps(source=value, map_options=options)
    return project_stars(value, **options)


def stellar_rgb(observation: Observation, *, white: float | None = None, softening: float | None = None) -> RGBImage:
    """Stretch the linear colour overlay on its original physical detector.

    Parameters
    ----------
    observation : Observation
        A measured stellar observation with colors specified.
    white, softening : float, optional
        Common linear white point and asinh softening. By default use the
        maximum channel across the image and linear transfer.

    Returns
    -------
    RGBImage
        Display pixels suitable for panels, with the original kpc edges.

    Notes
    -----
    Use the same explicit white point when comparing multiple detectors.
    The independently measured scientific maps remain unchanged.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> obs = viz.stellar_maps(result, colors={"total": (1, 0.6, 0.2)})
    >>> assert viz.stellar_rgb(obs).data.shape == (256, 256, 3)
    """
    if not isinstance(observation, Observation) or observation.geometry != "stellar" or observation.bands is None:
        raise ValueError("Supply measured stellar maps with linear colors.")
    if white is None:
        white = max(float(np.max(b.data)) for b in observation.bands.values()) or 1.0
    grid = observation.band("R")
    return RGBImage(
        observation.bands.to_rgb(white=white, softening=softening),
        x_edges=grid.x_edges,
        y_edges=grid.y_edges,
        x_units=grid.x_units,
        y_units=grid.y_units,
        x_label=grid.x_label,
        y_label=grid.y_label,
    )
