"""Pre-coloured detector pixels, independent of Matplotlib and scalar operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._arrays import bin_centers, checked_edges, edges_are_uniform, pixel_width, resolve_edges


@dataclass(frozen=True, eq=False)
class RGBImage:
    """A uniform RGB or RGBA image in detector order [y, x, channel].

    Attributes
    ----------
    data : array_like
        RGB or RGBA samples with shape (ny, nx, 3 or 4).
    extent : tuple[float, float, float, float] | None, optional
        Uniform pixel bounds (xmin, xmax, ymin, ymax).
    x_edges : ndarray | None, optional
        Increasing x boundaries, one more than the number of columns.
    y_edges : ndarray | None, optional
        Increasing y boundaries, one more than the number of rows.
    x_units : Any, optional
        Physical unit on the corresponding detector axis.
    y_units : Any, optional
        Physical unit on the corresponding detector axis.
    x_label : str | None, optional
        Human-readable detector axis label.
    y_label : str | None, optional
        Human-readable detector axis label.
    conversion_context : dict[str, float]
        Optional factors for physical unit conversion.

    See Also
    --------
    ImageData : Retain scalar measurements and unit-aware processing.

    Notes
    -----
    Supply uint8 channels or finite floating values in [0, 1], with straight
    alpha for RGBA. The data retain their original colours. The spatial
    shape, extent, pixel centres and axis units follow ImageData. Without
    edges the lower left pixel is centred at (0.5, 0.5).

    The last axis encodes colour, while the first two axes give detector rows and
    columns. Retain the source maps for quantitative comparisons. An RGB image can
    be registered in physical coordinates independently of its display colours.

    Examples
    --------
    Keep three columns and two rows of RGBA pixels.

    >>> from pynbodyext.imaging.image import RGBImage
    >>> import numpy as np
    >>> rgb = RGBImage(np.ones((2, 3, 4)))
    >>> assert rgb.data.shape == (2, 3, 4)
    """

    data: np.ndarray
    extent: tuple[float, float, float, float] | None = None
    x_edges: np.ndarray | None = None
    y_edges: np.ndarray | None = None
    x_units: Any = None
    y_units: Any = None
    x_label: str | None = None
    y_label: str | None = None
    conversion_context: dict[str, float] = field(default_factory=dict, kw_only=True)

    def __post_init__(self) -> None:
        pixels = np.asarray(self.data)
        if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or min(pixels.shape[:2]) == 0:
            raise ValueError("RGBImage requires a nonempty (ny, nx, 3) or (ny, nx, 4) array.")
        if np.ma.is_masked(self.data):
            raise ValueError("Use an alpha channel for transparent pixels.")
        if pixels.dtype.kind == "f":
            if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
                raise ValueError("Floating RGB and alpha channels must be finite and in [0, 1].")
        elif pixels.dtype != np.uint8:
            raise TypeError("Use uint8 or normalized floating RGB channels.")
        object.__setattr__(self, "data", pixels)
        x, y = resolve_edges(self.shape, extent=self.extent, x_edges=self.x_edges, y_edges=self.y_edges)
        if self.extent is not None and self.x_edges is None:
            # resolve_edges validates explicit arrays but generates extent edges with linspace.
            x = checked_edges(x, "x_edges", self.shape[1])
            y = checked_edges(y, "y_edges", self.shape[0])
        if not edges_are_uniform(x) or not edges_are_uniform(y):
            raise ValueError("RGBImage requires uniform detector edges.")
        object.__setattr__(self, "x_edges", x)
        object.__setattr__(self, "y_edges", y)
        if x is not None and y is not None:
            object.__setattr__(self, "extent", (float(x[0]), float(x[-1]), float(y[0]), float(y[-1])))
        object.__setattr__(self, "conversion_context", dict(self.conversion_context))

    @property
    def shape(self) -> tuple[int, int]:
        """Detector rows and columns, independent of the number of channels."""
        return self.data.shape[0], self.data.shape[1]

    @property
    def uniform(self) -> bool:
        """Report the uniform pixel spacing guaranteed by the RGB image geometry."""
        return True

    @property
    def x_centers(self) -> np.ndarray:
        """Return horizontal pixel centres in detector column order."""
        return bin_centers(self.x_edges, self.shape[1])

    @property
    def y_centers(self) -> np.ndarray:
        """Return vertical pixel centres in detector row order."""
        return bin_centers(self.y_edges, self.shape[0])

    @property
    def pixel_size(self) -> tuple[float, float]:
        """Pixel spacing in (dy, dx) order."""
        return pixel_width(self.y_edges, self.shape[0]), pixel_width(self.x_edges, self.shape[1])
