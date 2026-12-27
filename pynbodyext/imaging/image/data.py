"""``ImageData``: a 2-D array plus the metadata and the tools to work on it.

Most of this package operates on plain arrays, but a map carries more than
numbers: where its axes sit, what they are measured in, what to call them, what
the values are, and how they were produced.  :class:`ImageData` keeps those
together and is the entry point for the whole image layer::

    from pynbodyext.imaging import image

    velocity = image.ImageData.from_bins(bins2d, "vz.mean")
    velocity.process.smooth.gaussian(fwhm=2.0).process.psf.convolve(fwhm=3.0).display.imshow(colorbar=True)

How it is put together:

- :class:`ImageData` is a single class: it owns the values, the geometry, the
  metadata, the provenance (``.ops``) and the display methods, and it *composes*
  the capability families instead of inheriting them.  Each family is a small view
  object — :class:`~pynbodyext.imaging.image.smooth.SmoothOps`,
  :class:`~pynbodyext.imaging.image.psf.PsfOps`,
  :class:`~pynbodyext.plot.image.compose.ComposeOps`,
  :class:`~pynbodyext.imaging.image.adaptive.AdaptiveOps` — reached through
  ``image.process`` (``.smooth.gaussian(fwhm=2)``, ``.psf.convolve(...)``,
  ``.noise.poisson(...)``, ``.compose(other)``, ``.adaptive.bin(signal)``).
- See :mod:`~pynbodyext.imaging.image.ops` for the view hierarchy and
  registration of new image capabilities.
- Everyday display operations are grouped under ``image.display``
  (``normalize``, ``to_rgba``, ``draw``, ``imshow``, ``pcolormesh``,
  ``add_colorbar``), so no operation has two spellings.
- Methods that produce an image return a new :class:`ImageData` with the
  operation appended to :attr:`ops`; everything else returns what the free
  function returns (an array, a mask pair, an
  :class:`~pynbodyext.imaging.image.adaptive.AdaptiveMap`).  The free functions stay
  the implementation and the tested contract.

Three things vary between maps, and all three are supported here:

1. **The simple map** — both axes in the same units, evenly spaced (linear) bins.
   Give the ``extent`` and, if you like, one set of units and labels.
2. **Per-axis metadata** — ``x_units``/``y_units`` and ``x_label``/``y_label`` are
   independent, so an image whose axes are, say, ``kpc`` and ``K`` is ordinary.
3. **Bin edges that are not evenly spaced** — give ``x_edges``/``y_edges``
   (logarithmic, quantile, or any explicit edges) and the image knows its real
   geometry: ``pcolormesh``/``draw`` place the bins correctly, and anything that
   needs a single pixel size (``pixel_size``, ``imshow``) refuses rather than lying.

Pass either ``extent`` or both ``x_edges``/``y_edges``; the ``extent`` is derived
from the edges when only the latter are given.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from pynbodyext.imaging import _display  # noqa: TC001 - register the display family at runtime
from pynbodyext.imaging.registration import factor
from pynbodyext.util._type import ImageWidth  # noqa: TC001 - public annotations
from pynbodyext.util.arrays import (
    array_unit_context,
    array_unit_source,
    grid_context,
    physical_quantity,
    scalar_in_units,
    scaled_values,
    unit_label_for_storage,
)

from ._arrays import _pixels, bin_centers, edges_are_uniform, pixel_width, resolve_edges, shape_hint
from ._units import _unit_text
from .isophote_profile import IsophoteList  # noqa: TC001 - public annotations
from .kinemetry_profile import KinemetryProfile  # noqa: TC001 - public annotations
from .ops import OPERATIONS, ImageDataView, ImageOp, ImageOps, OpRegistrar, ProcessOps, register_ops

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from pynbodyext.calculate.bins.arrays import BinsArray
    from pynbodyext.calculate.bins.axes import BinAxis
    from pynbodyext.calculate.bins.result import BinNDResult
    from pynbodyext.util._type import UnitLike

    from ._ellipse import Detector
    from ._types import MapLike, MaskLike

__all__ = ["ImageData", "ImageOp", "OPERATIONS", "as_image", "register_ops"]


def _image_values(value: Any, target: Any, context: dict[str, float]) -> tuple[np.ndarray, Any]:
    """Capture the input's unit and epoch before adapting its mask or stripping metadata."""
    from pynbody import units

    raw = array_unit_context(value, context)
    array = _pixels(value)
    if not units.has_unit(raw):
        return array, target
    if target is None:
        return array, raw.units
    return scaled_values(array, factor(raw.units, target, context)), target


@dataclass(frozen=True)
class ImageData:
    """A 2-D image with the metadata needed to display, measure and process it.

    Parameters
    ----------
    data : array_like
        2-D array of values; the first axis is the y-direction, the second the
        x-direction (the convention of ``matplotlib.imshow``).
    extent : (float, float, float, float), optional
        ``(xmin, xmax, ymin, ymax)`` of a uniformly sampled image.  Shorthand for
        evenly spaced bin edges, and mutually exclusive with *x_edges*/*y_edges*
        (but derived from them when only those are given).
    x_edges, y_edges : array_like, optional
        Bin edges along each direction, with ``len(edges) == n + 1`` for ``n``
        columns or rows.  Edges need not be evenly spaced.  Give both or neither.
    x_units, y_units : object, optional
        Target units for each axis. Edges with units retain them by default.
    x_label, y_label : str, optional
        Names of the two axes.
    label : str, optional
        Name of the quantity the values represent (``"mass.sum"``, ``"vz.mean"``).
    units : object, optional
        Target unit of the values. A unit on the whole input array is inherited
        by default. An explicit target converts the input values.
    ops : tuple of ImageOp, optional
        Operations already applied, oldest first.  Filled in by the processing
        methods; plain construction starts empty.
    conversion_context : mapping, optional
        Additional unit conversion factors for this image. Any supplied factors
        must agree with the snapshot's cosmological factors.

    Returns
    -------
    ImageData
        Scalar measurement in [y, x] order with metadata and processing history.

    See Also
    --------
    as_image : Adapt existing images or typed bin results.

    Notes
    -----
    Use data[y, x] for measurement. Detector pixel size is (dy, dx) on uniform
    grids. Individual bin edges define the sampling on uneven axes. Display methods
    derive colours or artists without changing the measurement.

    Examples
    --------
    Compare uniform spatial axes with a logarithmic x grid and linear temperature
    axis.

    >>> from pynbodyext.imaging.image import ImageData
    >>> import numpy as np
    >>> image = ImageData(np.zeros((4, 5)), extent=(0, 5, 0, 4), x_units="kpc", y_units="kpc")
    >>> assert image.shape == (4, 5) and image.pixel_size == (1, 1)
    >>> art = image.display.imshow(colorbar=True)
    >>> assert np.allclose(art.get_extent(), (0, 5, 0, 4))
    >>> other = ImageData(np.zeros((3, 3)), x_edges=[1, 2, 4, 8], x_units="kpc", y_edges=[0, 1, 2, 3], y_units="K")
    >>> assert not other.uniform and np.allclose(other.x_centers, [1.5, 3, 6])
    >>> artist = other.display.draw()
    >>> assert type(artist).__name__ == "QuadMesh"
    """

    data: np.ndarray
    extent: tuple[float, float, float, float] | None = None
    x_edges: np.ndarray | None = None
    y_edges: np.ndarray | None = None
    x_units: UnitLike | None = None
    y_units: UnitLike | None = None
    x_label: str | None = None
    y_label: str | None = None
    label: str | None = None
    units: UnitLike | None = None
    ops: tuple[ImageOp, ...] = ()
    conversion_context: dict[str, float] = field(default_factory=dict, kw_only=True)

    def __post_init__(self) -> None:
        context = dict(self.conversion_context)
        array, label = _image_values(self.data, self.units, context)
        if array.ndim != 2:
            raise ValueError(f"ImageData expects a 2-D array, got shape {array.shape}.")
        object.__setattr__(self, "data", array)
        object.__setattr__(self, "units", label)
        edges = {}
        for axis in ("x", "y"):
            boundary = getattr(self, f"{axis}_edges")
            if boundary is not None:
                if np.ma.is_masked(boundary):
                    raise ValueError("Image edges cannot be masked.")
                name = f"{axis}_units"
                edges[axis], unit = _image_values(boundary, getattr(self, name), context)
                object.__setattr__(self, name, unit)
        x_edges, y_edges = resolve_edges(array.shape, extent=self.extent, x_edges=edges.get("x"), y_edges=edges.get("y"))
        object.__setattr__(self, "x_edges", x_edges)
        object.__setattr__(self, "y_edges", y_edges)
        span = None
        if x_edges is not None and y_edges is not None:
            span = (float(x_edges[0]), float(x_edges[-1]), float(y_edges[0]), float(y_edges[-1]))
        object.__setattr__(self, "extent", span)
        object.__setattr__(self, "ops", tuple(self.ops))
        object.__setattr__(self, "conversion_context", context)

    # ------------------------------------------------------------------
    # geometry
    # ------------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the image."""
        return (int(self.data.shape[0]), int(self.data.shape[1]))

    @property
    def ndim(self) -> int:
        """Number of dimensions: always 2."""
        return 2

    @property
    def x_centers(self) -> np.ndarray:
        """Centre of every column, in the units of the x axis.

        Notes
        -----
        Each column centre is the midpoint of its two x edges, even on a
        nonuniform grid. Without edges column j has coordinate j + 0.5.

        Examples
        --------
        >>> from pynbodyext.imaging.image import ImageData
        >>> im = ImageData([[1., 2.]], x_edges=[1, 2, 4], y_edges=[0, 1])
        >>> assert im.x_centers.tolist() == [1.5, 3.]
        """
        return bin_centers(self.x_edges, self.shape[1])

    @property
    def y_centers(self) -> np.ndarray:
        """Centre of every row, in the units of the y axis.

        Notes
        -----
        Entry i locates row i halfway between its two y edges. Without
        edges the first row starts at zero and has centre 0.5.

        Examples
        --------
        >>> from pynbodyext.imaging.image import ImageData
        >>> im = ImageData([[1.], [2.]], x_edges=[0, 1], y_edges=[1, 2, 4])
        >>> assert im.y_centers.tolist() == [1.5, 3.]
        """
        return bin_centers(self.y_edges, self.shape[0])

    @cached_property
    def x_uniform(self) -> bool:
        """Whether the columns are evenly spaced (pixel indices count as even)."""
        return edges_are_uniform(self.x_edges)

    @cached_property
    def y_uniform(self) -> bool:
        """Whether the rows are evenly spaced (pixel indices count as even)."""
        return edges_are_uniform(self.y_edges)

    @property
    def uniform(self) -> bool:
        """Whether both axes are evenly spaced, i.e. whether ``imshow`` applies."""
        return self.x_uniform and self.y_uniform

    @property
    def pixel_size(self) -> tuple[float, float]:
        """Size of one pixel as ``(dy, dx)``, in the units of the axes.

        Ready to pass as ``pixel_scale`` to the smoothing and PSF helpers.  Works
        when the bins are evenly spaced (or absent, in which case the axes are
        pixel indices and the size is 1).

        Raises
        ------
        ValueError
            If a direction has bin edges that are not evenly spaced, where no
            single pixel size exists.

        Notes
        -----
        Spacing follows array order (dy, dx). For uniform axes, divide each
        axis span by its own pixel count to recover these widths.

        Examples
        --------
        >>> from pynbodyext.imaging.image import ImageData
        >>> im = ImageData([[1., 2.]], extent=(0, 6, 0, 2))
        >>> assert im.pixel_size == (2., 3.)
        """
        return (pixel_width(self.y_edges, self.shape[0]), pixel_width(self.x_edges, self.shape[1]))

    def __array__(self, dtype: np.dtype[Any] | type[Any] | None = None, copy: bool | None = None) -> np.ndarray:
        """Expose the raw values, so ``np.asarray(image)`` does the obvious thing."""
        return np.array(self.data, dtype=dtype, copy=copy)

    @classmethod
    def register_ops(
        cls, name: str, view: type[ImageOps] | None = None, *, overwrite: bool = False
    ) -> type[ImageDataView] | OpRegistrar:
        """Register a capability view under ``image.<name>``.

        Lets a new family of image operations live in its own module without
        touching this class::

            @ImageData.register_ops("tessellation")
            class TessellationOps(ImageOps):
                def cells(self): ...

        Usable as a decorator or as a call; see
        :func:`~pynbodyext.imaging.image.ops.register_ops`.
        """
        return register_ops(name, view, overwrite=overwrite)

    @classmethod
    def views(cls) -> dict[str, type[ImageDataView]]:
        """The registered view *classes*, keyed by the attribute they answer to.

        Two entry points by default — ``display`` and ``process`` — plus whatever a
        plugin registered.  (``.ops`` on an instance is a different thing: the chain
        of operations already applied to that image.)

        Returns
        -------
        dict of str to type
            A copy, so the registry cannot be edited by accident.

        Examples
        --------
        >>> sorted(image.ImageData.views())  # doctest: +SKIP
        ['display', 'process']
        """
        return dict(OPERATIONS)

    def __getattr__(self, name: str) -> ImageDataView:
        """Resolve a registered capability view, e.g. ``image.tessellation``."""
        view = OPERATIONS.get(name)
        if name == "post" and (view is None or getattr(view, "_builtin_post", False)):
            from pynbodyext import _assembly

            # Module registration can precede a failed import. Confirm its
            # completion before using a built-in view or a replacement on retry.
            _assembly.ensure_image_view()
            view = OPERATIONS.get(name)
        if view is not None:
            return view(self)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    # ------------------------------------------------------------------
    # capability views
    # ------------------------------------------------------------------

    @property
    def process(self) -> ProcessOps:
        """Everything that changes the values: ``image.process.smooth.gaussian(…)``."""
        return cast("ProcessOps", OPERATIONS["process"](self))

    @property
    def display(self) -> _display.DisplayOps:
        """Display family: ``image.display.imshow(...)``, ``.contour(...)``, ``.to_rgba(...)``."""
        return cast("_display.DisplayOps", OPERATIONS["display"](self))

    # ------------------------------------------------------------------
    # derivation
    # ------------------------------------------------------------------

    def _replace_values(self, data: ArrayLike, overrides: dict[str, Any]) -> ImageData:
        """Keep inherited coordinates physical when selecting new axis units."""
        for axis, edges, source in (("x", self.x_edges, self.x_units), ("y", self.y_edges, self.y_units)):
            key, target = f"{axis}_edges", overrides.get(f"{axis}_units")
            if key not in overrides and edges is not None and source is not None and target is not None:
                overrides[key] = scaled_values(edges, factor(source, target, self.conversion_context))
                overrides.setdefault("extent", None)  # Recompute the span from both axes.
        return replace(self, data=cast("np.ndarray", data), **overrides)

    def _derived(
        self, data: ArrayLike, op_name: str, params: dict[str, Any] | None = None, **overrides: Any
    ) -> ImageData:
        """Return a copy carrying *data*, with *op_name* appended to :attr:`ops`.

        Used by the processing methods; everything that changes shape must pass
        its own ``x_edges``/``y_edges`` through ``overrides``.
        """
        recorded = {key: value for key, value in (params or {}).items() if value is not None}
        overrides.setdefault("ops", (*self.ops, ImageOp(op_name, recorded)))
        return self._replace_values(data, overrides)

    def with_data(self, data: ArrayLike, **overrides: Any) -> ImageData:
        """Return a copy with new values, keeping (or overriding) the metadata.

        Parameters
        ----------
        data : array_like
            Replacement values, with the same shape as this image.
        **overrides
            Any other field to replace, e.g. ``label`` or ``y_units``.

        Returns
        -------
        ImageData
            The new image, with the same provenance as this one.

        Examples
        --------
        Replace the values but keep the grid, units and history:

        >>> residual = density.with_data(data - model)  # doctest: +SKIP
        >>> residual.extent is None or residual.extent == density.extent  # doctest: +SKIP
        True

        Re-label in the same breath:

        >>> smoothed = density.with_data(smoothed_values, label="smoothed density")  # doctest: +SKIP

        Notes
        -----
        The processing methods (:meth:`~pynbodyext.imaging.image.smooth.SmoothOps.gaussian`
        and friends) are the same idea with the operation recorded; use this one when
        the values come from somewhere else.
        """
        shape = np.shape(array_unit_source(data))
        if shape != self.shape:
            raise ValueError(shape_hint(self.shape, shape, name="data"))
        return self._replace_values(data, overrides)

    # ------------------------------------------------------------------
    # calculator bridge
    # ------------------------------------------------------------------

    @classmethod
    def from_bins(
        cls,
        bins: BinNDResult,
        query: str,
        *,
        label: str | None = None,
        units: UnitLike | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        x_units: UnitLike | None = None,
        y_units: UnitLike | None = None,
    ) -> ImageData:
        """Build an image from one query of a 2-D :class:`BinNDResult`.

        The bin grid arrives as ``(x, y)`` — ``bins.shape_bins`` follows the axis
        order — and is transposed into the image convention of rows ``= y``,
        columns ``= x``.  Bin edges, per-axis units and axis names come from the
        binned result, so non-uniform bins (``mode="log"``, ``equaln``, explicit
        ``edges``) and axes measured in different units both work directly.

        Parameters
        ----------
        bins : BinNDResult
            A binned result with exactly two axes.
        query : str
            Query to display, e.g. ``"mass.sum"`` or ``"vz.mean"``.
        label : str, optional
            Name of the values; defaults to *query*.
        units : object, optional
            Convert measured values to this unit or label bare numbers.
        x_label, y_label, x_units, y_units : optional
            Axis labels and target units. Unit-bearing edges are converted.

        Returns
        -------
        ImageData
            The query as an image, with the geometry of that grid.

        Raises
        ------
        ValueError
            If the result is not 2-D, or an axis has gaps between its bins (such
            a grid is not an image).

        Examples
        --------
        >>> image = ImageData.from_bins(bins2d, "mass.sum")  # doctest: +SKIP
        >>> image.display.draw()  # doctest: +SKIP
        """
        ndim = getattr(bins, "ndim", None)
        if ndim != 2:
            raise ValueError(f"from_bins needs a 2-D binned result, got ndim={ndim}.")
        return cls.from_bins_array(
            bins[query],
            label=query if label is None else label,
            units=units,
            x_label=x_label,
            y_label=y_label,
            x_units=x_units,
            y_units=y_units,
        )

    @classmethod
    def from_bins_array(
        cls,
        array: BinsArray,
        *,
        label: str | None = None,
        units: UnitLike | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        x_units: UnitLike | None = None,
        y_units: UnitLike | None = None,
    ) -> ImageData:
        """Build an image from a single binned array (a ``BinsArray``).

        The array is laid out ``(x, y)``, like every binned result, and is
        transposed into the image convention of rows ``= y``, columns ``= x``; its
        bin edges, per-axis units and axis names come along.  This is what makes
        ``velocity.process.adaptive.bin(bins.s["count"])`` mean what it looks like, with no
        ``.T`` for the caller to remember.

        Parameters
        ----------
        array : BinsArray
            One query of a 2-D :class:`BinNDResult`, e.g. ``bins2d["mass.sum"]``.
        label : str, optional
            Name of the values; defaults to the array's own name.
        units : object, optional
            Convert measured values to this unit or label bare numbers.
        x_label, y_label, x_units, y_units : optional
            Axis labels and target units. Unit-bearing edges are converted.

        Returns
        -------
        ImageData
            The values as an image, with the geometry of their grid.

        Examples
        --------
        The same thing, spelled from the array's side:

        >>> image = ImageData.from_bins_array(bins2d["mass.sum"])  # doctest: +SKIP
        >>> image = bins2d["mass.sum"].image  # doctest: +SKIP
        >>> image.display.draw(cmap="inferno", colorbar=True)  # doctest: +SKIP

        Raises
        ------
        TypeError
            If *array* did not come from a binned result.
        ValueError
            If the result is not 2-D, or an axis has gaps between its bins.
        """
        from pynbody.array import SimArray

        bins = getattr(array, "bins", None)
        if bins is None:
            raise TypeError(f"from_bins_array needs a binned array, got {type(array).__name__}.")
        axes = bins.axes
        if len(axes) != 2:
            raise ValueError(f"from_bins_array needs a 2-D binned result, got {len(axes)} axes.")
        if not all(axis.is_continuous for axis in axes):
            raise ValueError("A grid with gaps between bins is not contiguous and cannot be drawn as an image.")
        data = array.grid.T
        return cls(
            conversion_context=grid_context(bins),
            data=data if units is None else SimArray(data, array.units, copy=False),
            x_edges=axes[0].edges,
            y_edges=axes[1].edges,
            x_units=axes[0].units if x_units is None else x_units,
            y_units=axes[1].units if y_units is None else y_units,
            x_label=_axis_name(axes[0]) if x_label is None else x_label,
            y_label=_axis_name(axes[1]) if y_label is None else y_label,
            label=getattr(array, "name", None) if label is None else label,
            units=array.units if units is None else units,
        )

    # ------------------------------------------------------------------
    # Scalar diagnostics and transformations
    # ------------------------------------------------------------------

    def gini(self, *, mask: MaskLike = None, surface_brightness: bool = False) -> float:
        """Gini coefficient of selected pixels.

        Parameters
        ----------
        mask : image-like of bool, optional
            True selects a pixel. All finite pixels participate by default.
        surface_brightness : bool, default False
            Multiply intensities by pixel areas before ranking.

        Returns
        -------
        float
            Zero for uniform absolute flux, one for a single bright pixel.

        Notes
        -----
        Sort at least two selected absolute fluxes f_i in ascending order.
        For ranks from one to n, the coefficient is
        sum((2i - n - 1) f_i) / ((n - 1) sum(f_i)). The total must be positive.

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.imaging.image import ImageData
        >>> im = ImageData([[1., 1.]], x_edges=[0, 1, 3], y_edges=[0, 1])
        >>> assert im.gini() == 0
        >>> assert np.isclose(im.gini(surface_brightness=True), 1 / 3)
        """
        return self.process.morphology.gini(mask=mask, surface_brightness=surface_brightness)

    def m20(self, *, mask: MaskLike = None, surface_brightness: bool = False) -> float:
        """Moment of the brightest pixels.

        Parameters
        ----------
        mask : image-like of bool, optional
            True selects a pixel. All finite pixels participate by default.
        surface_brightness : bool, default False
            Multiply intensities by pixel areas before computing moments.

        Returns
        -------
        float
            Logarithmic moment fraction, negative infinity when the
            brightest selection lies entirely at the centroid.

        Notes
        -----
        For selected nonnegative fluxes, let M_i = f_i r_i^2 with distances
        from the flux centroid. Return log10(sum(M_bright) / sum(M_i)).
        Include pixels in descending flux order through 20 percent of the
        total flux, including ties at the cutoff. A positive total moment
        is required. The two spatial axes must have compatible units.

        Examples
        --------
        >>> from pynbodyext.imaging.image import ImageData
        >>> assert ImageData([[1., 0., 1.]]).m20() == 0
        >>> assert ImageData([[1., 8., 1.]]).m20() == float("-inf")
        """
        return self.process.morphology.m20(mask=mask, surface_brightness=surface_brightness)

    def _physical_width(self, fwhm: ImageWidth) -> ImageWidth:
        from pynbody import units

        if isinstance(fwhm, str):
            fwhm = units.Unit(fwhm)
        if not (units.is_unit(fwhm) or units.has_units(fwhm)):
            return fwhm
        if not self.uniform or self.y_units is None or self.x_units is None:
            raise ValueError("A physical kernel width requires two uniform axes with units.")

        return (
            scalar_in_units(fwhm, self.y_units, "width", **self.conversion_context),
            scalar_in_units(fwhm, self.x_units, "width", **self.conversion_context),
        )

    def psf(self, *, fwhm: ImageWidth, mask: MaskLike = None) -> ImageData:
        """Convolve with a Gaussian PSF specified in axis units on a regular grid.

        Notes
        -----
        The Gaussian dispersion is FWHM / sqrt(8 ln 2). Specify the full
        width in axis coordinates or supply a physical width for conversion
        on two uniform axes with units.

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.imaging.image import ImageData
        >>> im = ImageData(np.eye(9))
        >>> assert 0 < im.psf(fwhm=2.).data[4, 4] < 1
        """
        return self.process.psf.convolve(fwhm=self._physical_width(fwhm), mask=mask)

    def smooth(self, *, sigma: ImageWidth, mask: MaskLike = None) -> ImageData:
        """Smooth with the existing Gaussian filter, including its reflected boundaries.

        Notes
        -----
        Sigma measures the Gaussian standard deviation in axis coordinates.
        Reflection extends the image at its edges and preserves a constant
        field. Use psf when specifying the full width at half maximum.

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.imaging.image import ImageData
        >>> im = ImageData(np.ones((8, 9)))
        >>> assert np.allclose(im.smooth(sigma=1.).data, im.data)
        """
        return self.process.smooth.gaussian(sigma=self._physical_width(sigma), mask=mask)

    def noise(self, *, sigma: float, seed: int, mask: MaskLike = None) -> ImageData:
        """Add reproducible Gaussian noise with sigma in the field's units.

        Notes
        -----
        Selected values receive additive zero-mean Gaussian deviations with
        standard deviation sigma. Reuse the same nonnegative integer seed
        and selection for paired trials with identical noise.

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.imaging.image import ImageData
        >>> im = ImageData(np.zeros((4, 5)))
        >>> noisy = im.noise(sigma=0.1, seed=7)
        >>> assert np.array_equal(noisy.data, im.noise(sigma=0.1, seed=7).data)
        """
        if type(seed) is not int or seed < 0:
            raise ValueError("Supply a nonnegative integer seed")
        return self.process.noise.gaussian(sigma=sigma, rng=seed, mask=mask)

    def clumps(
        self,
        threshold: float | UnitLike,
        *,
        connectivity: int = 8,
        min_pixels: int = 1,
        surface_brightness: bool = False,
    ) -> dict[str, np.ndarray]:
        """Label connected pixels above threshold and measure each region's morphology.

        Notes
        -----
        Finite values at or above threshold form connected components.
        Connectivity 4 joins edge neighbours, while 8 also joins corners.
        Keep regions with at least min_pixels pixels. The count array lists
        sizes in label order, starting with label one.

        Examples
        --------
        >>> from pynbodyext.imaging.image import ImageData
        >>> im = ImageData([[1., 0.], [0., 1.]])
        >>> assert im.clumps(1.)["count"].tolist() == [2]
        >>> assert im.clumps(1., connectivity=4)["count"].tolist() == [1, 1]
        """
        from .segments import segment

        return segment(
            self, threshold, connectivity=connectivity, min_pixels=min_pixels, surface_brightness=surface_brightness
        )

    def isophote(self, threshold: float | UnitLike, *, upper: float | UnitLike | None = None) -> dict[str, Any]:
        """Measure the area, centroid, axis ratio and position angle of a brightness band.

        Notes
        -----
        Select values in [threshold, upper), with no upper limit by default.
        Weight the centroid and second moments by pixel area, including
        each rectangle's internal variance of width squared divided by 12.
        The axis ratio is the square root of the smaller moment eigenvalue
        divided by the larger one. Position angle runs from +x toward +y
        modulo 180 degrees.

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.imaging.image import ImageData
        >>> shape = ImageData([[2., 2., 3.]]).isophote(2., upper=3.)
        >>> assert float(shape["area"]) == 2 and np.isclose(shape["axis_ratio"], .5)
        """
        from pynbody import units
        from pynbody.array import SimArray

        from .isophotes import isophote_shape

        def coordinate(values: Any, unit: Any) -> Any:
            if values is None or unit is None:
                return values
            return physical_quantity(SimArray(values, unit), self.conversion_context)

        # A bare threshold always compares to the numbers shown in the image.
        target = "1" if self.units is None or isinstance(self.units, units.NoUnit) else self.units
        return isophote_shape(
            self.data,
            scalar_in_units(threshold, target, "threshold", **self.conversion_context),
            upper=None if upper is None else scalar_in_units(upper, target, "upper", **self.conversion_context),
            x_edges=coordinate(self.x_edges, self.x_units),
            y_edges=coordinate(self.y_edges, self.y_units),
        )

    def _ellipse_detector(self, mask: MaskLike, x0: float | None, y0: float | None) -> Detector:
        from ._arrays import aligned_mask, typical_width, validity_mask
        from ._ellipse import detector

        pixels = self.data
        if mask is not None:
            pixels = np.where(validity_mask(pixels, aligned_mask(mask)), pixels, np.nan)
        widths = typical_width(self.x_edges), typical_width(self.y_edges)
        return detector(self, pixels, widths, x0, y0)

    def fit_isophotes(
        self,
        sma: float | tuple[float, ...] | list[float] | np.ndarray | None = None,
        *,
        sma0: float | None = None,
        minsma: float | None = None,
        maxsma: float | None = None,
        step: float = 0.1,
        linear: bool = False,
        x0: float | None = None,
        y0: float | None = None,
        eps: float = 0.2,
        pa: float = 0.0,
        fix_center: bool = False,
        fix_eps: bool = False,
        fix_pa: bool = False,
        method: str = "auto",
        sampling: str = "polar",
        minit: int = 10,
        maxit: int = 50,
        conver: float = 0.05,
        fflag: float = 0.7,
        nclip: int = 0,
        sclip: float = 3.0,
        mask: MaskLike = None,
        threads: int = 0,
    ) -> IsophoteList:
        """Fit elliptical isophotes and measure a radial light profile on a linear image.

        Requires the C++ extension and compatible coordinates on both axes.
        Start near the galaxy centre on a ring with a clear negative gradient.

        Parameters
        ----------
        sma : float or sequence of float, optional
            One positive semimajor axis or an increasing vector. Use bare
            distances in x-axis units for all coordinates and radii.
        sma0 : float, optional
            Starting ring. Defaults to the middle explicit radius or ten
            pixel widths clamped to the generated interval.
        minsma, maxsma : float, optional
            Inclusive bounds when sma is omitted. Defaults are two pixel
            widths and half the shorter image span.
        step : float, default 0.1
            Positive fractional increment or distance for a linear grid.
        linear : bool, default False
            Generate radii by adding step or by multiplying by 1 + step.
        x0, y0 : float, optional
            Starting centre, defaulting to the midpoint of the image edges.
        eps : float, default 0.2
            Ellipticity 1 - b/a in [0, 0.95].
        pa : float, default 0
            Major-axis angle in radians from +x towards +y, modulo pi.
        fix_center, fix_eps, fix_pa : bool, default False
            Hold the respective geometry parameters constant.
        method : {"auto", "classic", "simultaneous"}, default "auto"
            Classic corrects the largest free harmonic term at each step.
            Simultaneous updates all free geometry parameters together.
            Auto starts with classic and can switch to simultaneous updates
            when convergence is slow.
        sampling : {"polar", "eccentric"}, default "polar"
            Sample by polar angle or uniformly in eccentric anomaly.
            The same angular variable defines the harmonic basis.
        minit, maxit : int, optional
            Minimum and maximum iterations, default 10 and 50. Double
            the minimum at the starting radius, up to maxit.
        conver : float, default 0.05
            Tolerance relative to the residual scatter times sqrt(2).
        fflag : float, default 0.7
            Minimum usable fraction of the angular samples.
        nclip : int, default 0
            Number of symmetric intensity clipping passes per sample set.
        sclip : float, default 3
            Clipping distance in sample standard deviations.
        mask : image-like of bool, optional
            True includes a pixel. Plain masks use (y, x) image order.
        threads : int, default 0
            Maximum OpenMP workers for this fit. Zero selects automatically,
            one runs serially. Builds without OpenMP always run serially.

        Returns
        -------
        IsophoteList
            Index a ring to plot it or inspect its sampled coordinates.
            Columns are ordered by sma. Geometry includes x0,
            y0, eps and pa. Mean intens, rms and both mean intensity
            errors share image units. int_err conditions on the sampled
            ellipse. int_err_fit accounts for refitting the free geometry
            at fixed sma. grad and grad_error are per unit
            distance. a3, b3, a4 and b4 are dimensionless deviations.
            x0_err, y0_err, ellip_err, pa_err and a3_err through b4_err
            give formal uncertainties. tflux_e and tflux_c sum pixels
            inside the ellipse and the matching circle, respectively.
            n_data, n_flag and n_iter count used samples, rejected samples
            and iterations. valid selects converged (stop_code 0) or
            fixed (4) rings. Other codes indicate poor coverage (1),
            iteration limit (2), deficient rank (3) or unstable gradient
            or geometry (5). Unavailable measurements are NaN.

        Notes
        -----
        Fit the first two harmonics to bilinear samples. Use their
        amplitudes and the local gradient to correct the geometry.
        Normalize higher sine and cosine terms by sma times abs(grad).
        Propagate shared bilinear pixels into the errors assuming equal
        noise variance and independent input pixels. Prior smoothing can
        introduce additional correlations. Fixed parameters report NaN
        errors. All methods use a stable shape correction near a circle,
        where the position angle becomes poorly constrained. A circle
        has no preferred angle.
        Without edges the first pixel centre is (0.5, 0.5).

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.imaging.image import ImageData
        >>> y, x = np.indices((81, 81)) - 40
        >>> image = ImageData(np.exp(-(x**2 + (y / 0.7) ** 2) / 450))
        >>> fit = image.fit_isophotes([10, 20, 30])
        >>> assert fit.valid.all() and np.allclose(fit.eps, 0.3, atol=0.002)
        >>> assert fit.get_closest(19).sma == 20 and fit[0].intensity > fit[1].intensity
        """
        from ._ellipse import fit

        return fit(
            self,
            self._ellipse_detector(mask, x0, y0),
            sma,
            sma0,
            minsma,
            maxsma,
            step,
            linear,
            eps=eps,
            pa=pa,
            fix_center=fix_center,
            fix_eps=fix_eps,
            fix_pa=fix_pa,
            method=method,
            sampling=sampling,
            minit=minit,
            maxit=maxit,
            conver=conver,
            fflag=fflag,
            nclip=nclip,
            sclip=sclip,
            threads=threads,
        )

    def kinemetry(
        self,
        sma: float | tuple[float, ...] | list[float] | np.ndarray | None = None,
        *,
        x0: float | None = None,
        y0: float | None = None,
        pa_deg: float | None = None,
        q: float | None = None,
        q_bounds: tuple[float, float] = (0.2, 1.0),
        n_samples: int | None = None,
        min_coverage: float = 0.75,
        min_k1: float = 0.0,
        mask: MaskLike = None,
        error: np.typing.ArrayLike | None = None,
        error_bins: np.typing.ArrayLike | None = None,
    ) -> KinemetryProfile:
        """Fit kinematic ellipses and odd velocity harmonics at a fixed centre.

        Parameters
        ----------
        sma : scalar, sequence or SimArray, optional
            Positive, increasing semimajor axes in x-axis units or compatible
            physical lengths. By default sample (j + 1.1**j) pixel widths from
            j = 1 to half the shorter detector span.
        x0, y0 : float, optional
            Fixed centre in common x-axis units. Defaults to the image midpoint.
        pa_deg : float, optional
            Fix the harmonic reference angle from +x towards +y in degrees.
            Omit to search all orientations at each radius.
        q : float, optional
            Fix the minor-to-major ratio in (0, 1]. Omit to fit it per ring.
        q_bounds : pair of float, optional
            Inclusive limits for a free q, default (0.2, 1.0).
        n_samples : int, optional
            Even number of equally spaced eccentric anomalies from 12 to 65536.
            By default use about one sample per pixel of a circle, with 32 to 4096 points.
        min_coverage : float, optional
            Required fraction of usable samples in (0, 1], default 0.75.
        min_k1 : float, optional
            Rotation floor in input velocity units, default zero. At or below
            this amplitude suppress the receding angle and k5_over_k1.
        mask : array-like, optional
            True includes a pixel. Raw masks use image order, typed bin masks
            use bin order. All four interpolation neighbours must be usable.
        error : array-like, optional
            One-sigma errors of the mean velocity per pixel in
            image units or a compatible SimArray. Nonpositive or nonfinite
            errors exclude pixels. Omit for unweighted harmonic fits.
        error_bins : integer array, optional
            Labels for shared velocity errors, in the same order as error.
            Pixels in one nonnegative bin share a single error source.
            Use -1 outside the footprint. Omit for independent pixels.

        Returns
        -------
        KinemetryProfile
            One row per semimajor axis, including unsuccessful fits.
            Read pa_deg for the receding side, q for the flattening,
            k1 for the rotation amplitude and k5_over_k1 for deviations.
            Inspect valid, coverage and stop_code before interpreting them.

        Notes
        -----
        The native solver minimizes the norm of A1, A3 and B3 on
        independent rings. Fit A0 and odd sine and cosine terms through
        order five in the frame of axis_pa_deg. A negative B1 reverses
        the directed PA. Angular errors from refitting are excluded.

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.imaging.image import ImageData
        >>> y, x = np.indices((101, 121)) - np.array([50, 60])[:, None, None]
        >>> field = ImageData(120 * x / np.sqrt(9 + x*x + (y / 0.7)**2))
        >>> rings = field.kinemetry([15, 20, 30])
        >>> np.testing.assert_allclose(rings.q, 0.7, atol=0.003)
        >>> assert rings.valid.all() and max(rings.k5_over_k1) < 0.001
        """
        from ._kinemetry import fit

        uncertainty = None if error is None else as_image(error)
        labels = None if error_bins is None else as_image(error_bins)
        for name, auxiliary in (("error", uncertainty), ("error_bins", labels)):
            if auxiliary is not None and auxiliary.shape != self.shape:
                raise ValueError(shape_hint(self.shape, auxiliary.shape, name=name))
        return fit(
            self,
            self._ellipse_detector(mask, x0, y0),
            sma=sma,
            pa_deg=pa_deg,
            q=q,
            q_bounds=q_bounds,
            n_samples=n_samples,
            min_coverage=min_coverage,
            min_k1=min_k1,
            error=uncertainty,
            error_bins=labels,
        )

    def _image_payload(self) -> dict[str, object]:
        return {
            "data": self.data,
            "extent": self.extent,
            "x_edges": self.x_edges,
            "y_edges": self.y_edges,
            "x_units": unit_label_for_storage(self.x_units),
            "y_units": unit_label_for_storage(self.y_units),
            "units": unit_label_for_storage(self.units),
            "conversion_context": self.conversion_context,
            "x_label": self.x_label,
            "y_label": self.y_label,
            "label": self.label,
            "ops": tuple((op.name, op.params) for op in self.ops),
        }

    def __repr__(self) -> str:
        parts = [f"shape={self.shape}"]
        if self.extent is not None:
            parts.append(f"extent={self.extent}")
        if self.label is not None or self.units is not None:
            unit_text = _unit_text(self.units)
            parts.append(f"label={self.label!r}" if unit_text is None else f"label={self.label!r} [{unit_text}]")
        if self.ops:
            parts.append("ops=" + " → ".join(repr(op) for op in self.ops))
        return f"ImageData({', '.join(parts)})"


def _axis_name(axis: BinAxis) -> str:
    """Display name of an axis: its property when that is a plain name, else its alias."""
    prop = getattr(axis, "prop", None)
    return prop if isinstance(prop, str) else str(getattr(axis, "alias", ""))


def as_image(value: MapLike) -> ImageData:
    """Interpret *value* as an image: an :class:`ImageData`, a binned array, or an array.

    Parameters
    ----------
    value : ImageData, BinsArray or array_like
        The thing to interpret.

    Returns
    -------
    ImageData
        The image (the same object when *value* already is one).

    Raises
    ------
    TypeError
        If *value* is neither image-like nor a 2-D array.

    See Also
    --------
    ImageData : Specify explicit physical edges on construction.

    Notes
    -----
    Raw arrays use image order (ny, nx). A typed bin column such as
    ``bins2d["mass.sum"]`` carries edges, units and labels. Its (nx, ny) grid
    is transposed once, even when the grid is square.

    Examples
    --------
    Preserve row order when adapting a plain array.

    >>> from pynbodyext.imaging.image import as_image
    >>> import numpy as np
    >>> a = as_image(np.arange(6).reshape(2, 3))
    >>> assert a.data[1, 2] == 5 and as_image(a) is a
    """
    if isinstance(value, ImageData):
        return value
    if getattr(value, "bins", None) is not None and hasattr(value, "grid"):
        return ImageData.from_bins_array(cast("BinsArray", value))
    shape = np.shape(value)
    if len(shape) != 2:
        raise TypeError(
            f"as_image expects an ImageData, a binned array or a 2-D array, got {type(value).__name__} "
            f"with shape {shape}."
        )
    return ImageData(cast("np.ndarray", value))
