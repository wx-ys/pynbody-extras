"""Convert explicit pixel arrays without loading a live bin or observation plan."""

from __future__ import annotations

from collections.abc import Mapping, Sequence  # noqa: TC003 - runtime type hints
from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext import calculate as _calculate  # noqa: TC001 - resolve ImagePlan only for runtime type hints
from pynbodyext.calculate.bins._viz_arrays import column
from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.volume import MultibandImage, RenderResult

__all__ = ["image"]


def _select(source: Any, key: Any) -> Any:
    """Unwrap a saved result or select a typed field before considering raw arrays."""
    from pynbodyext.calculate import BinND, BinNDResult, Observation, ObservationPlan, RenderPlan, Result, SavedBins

    if isinstance(source, Result):
        source = source.value
    if isinstance(source, (BinND, BinNDResult, SavedBins)):
        if key is None:
            raise ValueError("Choose a bin column with key=...")
        return source[key]
    if key is None:
        return source
    if isinstance(source, (Observation, ObservationPlan)):
        # Named scientific maps keep precedence over identically named RGB bands.
        try:
            return source.image(key)
        except KeyError:
            if isinstance(source, RenderPlan) or (isinstance(source, Observation) and source.bands is not None):
                return source.band(key)
            raise
    if isinstance(source, RenderResult):
        source = source.multiband()
    if isinstance(source, MultibandImage):
        return source[key]
    raise TypeError("Only a binned source, observation or multiband image takes a selection key.")


def _check_options(options: Mapping[str, Any]) -> None:
    if options:
        raise TypeError("Geometry, units and masks can only be supplied for new arrays.")


def _array_image(
    value: Any,
    *,
    axes: Sequence[str] = ("y", "x"),
    edges: Any = None,
    units: Any = None,
    mask: Any = None,
    **geometry: Any,
) -> ImageData:
    if tuple(axes) not in (("x", "y"), ("y", "x")):
        raise ValueError("Supply image axes in input order, ('y', 'x') or ('x', 'y').")
    shape = np.shape(value)
    if len(shape) != 2:
        raise ValueError("An image requires a two-dimensional scalar array.")
    context = dict(geometry.pop("conversion_context", {}))
    data, label = column(value, units, mask, shape, physical=False, context=context)
    if edges is not None:
        if len(edges) != 2 or "x_edges" in geometry or "y_edges" in geometry:
            raise ValueError("Supply exactly two edge vectors in array-axis order.")
        geometry.update({f"{axis}_edges": edge for axis, edge in zip(axes, edges, strict=True)})
    return ImageData(data.T if axes[0] == "x" else data, units=label, conversion_context=context, **geometry)


def image(source: Any, *, key: Any = None, **options: Any) -> ImageData | _calculate.ImagePlan:
    """Adapt a scalar array, Bin2D field or named multiband channel to ImageData or ImagePlan.

    Parameters
    ----------
    source : object
        Scalar 2-D array, bin column, measured image, observation or compatible
        plan.
    key : str, optional
        Bin query or output name. Required for unselected bins.
    **options : keyword arguments
        For new arrays, declare axes, edges in dimension order, units and a mask.

    Returns
    -------
    ImageData or ImagePlan
        Measured pixels in [y, x] order with field units and available edges, or
        a calculator producing those pixels.

    See Also
    --------
    grid : Adapt a 3-D array before projecting it.

    Notes
    -----
    Plain 2-D arrays have rows y and columns x by default. Set axes=("x", "y")
    for an array in bin order. Optional edges and a Boolean mask use the
    same order as the input array. Bin fields carry their own geometry.
    For observations and plans, key selects a map first, then a linear band.

    Masked samples become NaN. No display stretch, deposition or integration is
    applied.

    Examples
    --------
    Read bin-ordered temperature data in K with two x and three y cells.

    >>> from pynbodyext import viz
    >>> m = viz.image([[1, 2, 3], [4, 5, 6]], axes=("x", "y"), units="K")
    >>> assert m.data.shape == (3, 2) and m.data[2, 1] == 6
    """
    # BinsArray subclasses SimArray and carries axes. Only exact array types
    # may bypass selection and the typed bin/image adapters.
    if key is None:
        if isinstance(source, ImageData):
            _check_options(options)
            return source
        if type(source) in (list, tuple, np.ndarray, SimArray, np.ma.MaskedArray):
            return _array_image(source, **options)
    from pynbodyext.calculate import (
        BinsArray,
        CalculatorBase,
        Field2D,
        ImagePlan,
        MapJob,
        Observation,
        ObservationPlan,
        VolumeData,
        VoronoiData,
    )

    source = _select(source, key)
    if isinstance(source, (Field2D, MapJob, ImageData, ImagePlan)):
        _check_options(options)
        return source if isinstance(source, (ImageData, ImagePlan)) else source.image
    if isinstance(source, (RenderResult, MultibandImage, Observation, ObservationPlan)):
        raise ValueError("Choose an image or band with key=...")
    if isinstance(source, (CalculatorBase, BinsArray, VolumeData, VoronoiData, SimSnap)):
        raise TypeError("Select a two-dimensional scalar field or project a volume first.")
    return _array_image(source, **options)
