"""Views onto an image: the shared base, the capability views, and their registry.

Two kinds of object in this package mean "an :class:`ImageData`, seen from a
particular angle":

- a **capability view** — ``image.process.smooth``, ``.psf``, ``.compose``, ``.adaptive``
  — which exposes one family of operations (all of them derive from
  :class:`ImageOps`);
- a **result that is also an image** — :class:`~pynbodyext.imaging.image.adaptive.AdaptiveMap`,
  whose painted map is an ``ImageData``.

Both need the image's geometry, units and labels, so that forwarding lives here,
once, in :class:`ImageDataView`.  Subclasses only add what is theirs.

New capability families do not require touching :class:`ImageData` (and certainly
not its base classes): define a subclass and register it::

    from pynbodyext.imaging.image import ImageData, ImageOps


    @ImageData.register_ops("tessellation")
    class TessellationOps(ImageOps):
        def cells(self, size="1 kpc"):
            return self.derive(tessellate_function(self.data, size), "tessellate", {"size": size})


    image.tessellation.cells()  # the view is found through the registry
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from ._arrays import aligned_values, validity_mask, value_limits

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from pynbodyext.plot.image.compose import ComposeOps
    from pynbodyext.util._type import UnitLike

    from ._types import MapLike, MaskLike
    from .adaptive import AdaptiveOps
    from .data import ImageData
    from .noise import NoiseOps
    from .psf import PsfOps
    from .smooth import SmoothOps
else:
    from typing import ForwardRef

    from pynbodyext.util._type import annotation_names  # noqa: F401 - evaluated by ForwardRef

    # The image package registers these names after ImageData is defined.
    ImageData = ForwardRef("annotation_names()['ImageData']")
    MaskLike = ForwardRef("annotation_names()['MaskLike']")

__all__ = ["OPERATIONS", "ImageDataView", "ImageOp", "ImageOps", "ProcessOps", "register_ops"]

#: Registered views, keyed by the attribute they answer to.
OPERATIONS: dict[str, type[ImageDataView]] = {}


def _describe(value: MapLike) -> str:
    """Compact rendering of one recorded operation parameter."""
    if isinstance(value, np.ndarray):
        return f"<array {value.shape}>"
    if hasattr(value, "shape") and hasattr(value, "extent") and hasattr(value, "data"):
        return f"<ImageData {value.shape}>"  # an image passed as an argument
    return repr(value)


@dataclass(frozen=True)
class ImageOp:
    """One operation applied to an image, recorded for provenance.

    Parameters
    ----------
    name : str
        Name of the free function that did the work, e.g. ``"gaussian_smooth"``.
    params : dict
        The arguments it was called with; treat as read-only.

    Returns
    -------
    ImageOp
        Operation name and its recorded parameter mapping.

    See Also
    --------
    ImageData : Read the sequence of operations attached to an image.

    Notes
    -----
    A history entry describes how an image was processed. It carries neither the
    original pixels nor a guarantee that a stochastic draw can be repeated without
    its seed.

    Examples
    --------
    Record a Gaussian of full width two pixels.

    >>> from pynbodyext.imaging.image import ImageOp
    >>> op = ImageOp("gaussian_smooth", {"fwhm": 2.0})
    >>> assert op.params["fwhm"] == 2 and "gaussian_smooth" in repr(op)
    """

    name: str
    params: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        arguments = ", ".join(f"{key}={_describe(value)}" for key, value in self.params.items())
        return f"{self.name}({arguments})"


def register_ops(
    name: str, view: type[ImageDataView] | None = None, *, overwrite: bool = False
) -> type[ImageDataView] | OpRegistrar:
    """Register an image capability under a new attribute name.

    Parameters
    ----------
    name : str
        Name of the attribute to install on images.
    view : ImageDataView subclass, optional
        New capability class. Omit for use as a decorator.
    overwrite : bool, default False
        Replace an existing registration under this name.

    Returns
    -------
    type or decorator
        Registered view class or decorator waiting for one.

    Raises
    ------
    KeyError
        If *name* is taken and *overwrite* is false.
    TypeError
        If *view* is not an :class:`ImageDataView` subclass.

    See Also
    --------
    ImageDataView : Implement the required view interface.

    Notes
    -----
    Usable as a decorator (``@ImageData.register_ops("name")``) or as a call.
    A capability family registers an :class:`ImageOps` subclass; a container of
    families (like :class:`ProcessOps`) registers an :class:`ImageDataView`.

    Registration affects all images in this process. Choose a unique name and avoid
    replacing an existing operation unintentionally.

    Examples
    --------
    In a fresh process, install a view and inspect the original scalar image.

    >>> from pynbodyext.imaging.image.data import register_ops
    >>> from pynbodyext.imaging.image import ImageDataView
    >>> cls = register_ops("example_view", ImageDataView)
    >>> assert cls is ImageDataView and image.example_view.data is image.data
    """

    def register(view_class: type[ImageDataView]) -> type[ImageDataView]:
        if not (isinstance(view_class, type) and issubclass(view_class, ImageDataView)):
            raise TypeError(f"{view_class!r} must be an ImageDataView (or ImageOps) subclass.")
        existing = OPERATIONS.get(name)
        if existing is not None and existing is not view_class and not overwrite:
            raise KeyError(f"A capability named {name!r} is already registered; pass overwrite=True to replace it.")
        OPERATIONS[name] = view_class
        return view_class

    return register(view) if view is not None else register


@dataclass(frozen=True)
class ImageDataView:
    """Expose read-only accessors for the data and geometry of one scalar image.

    Attributes
    ----------
    image : ImageData
        Measured scalar image in [y, x] order with its existing units and
        geometry.

    See Also
    --------
    ImageOps : Add helpers for deriving measurements.

    Notes
    -----
    The view holds the image as :attr:`image` and re-exposes what every view is
    asked for — values, shape, geometry, units, labels — so subclasses (capability
    views, :class:`AdaptiveMap`) declare only the attributes that are their own.

    Attributes are read-only: writing to a view is not how anything here is
    meant to work.

    The view retains the original pixel order. The image and its arrays stay
    shared.

    Examples
    --------
    Use a preloaded scalar ImageData named image.

    >>> from pynbodyext.imaging.image import ImageDataView
    >>> v = ImageDataView(image)
    >>> assert v.data is image.data and v.extent == image.extent
    """

    image: ImageData

    @property
    def data(self) -> np.ndarray:
        """Values of the image."""
        return self.image.data

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the image."""
        return self.image.shape

    @property
    def ndim(self) -> int:
        """Number of dimensions: always 2."""
        return self.image.ndim

    @property
    def extent(self) -> tuple[float, float, float, float] | None:
        """``(xmin, xmax, ymin, ymax)`` of the image."""
        return self.image.extent

    @property
    def x_edges(self) -> np.ndarray | None:
        """Bin edges along x."""
        return self.image.x_edges

    @property
    def y_edges(self) -> np.ndarray | None:
        """Bin edges along y."""
        return self.image.y_edges

    @property
    def x_centers(self) -> np.ndarray:
        """Centre of every column."""
        return self.image.x_centers

    @property
    def y_centers(self) -> np.ndarray:
        """Centre of every row."""
        return self.image.y_centers

    @property
    def x_uniform(self) -> bool:
        """Whether the columns are evenly spaced."""
        return self.image.x_uniform

    @property
    def y_uniform(self) -> bool:
        """Whether the rows are evenly spaced."""
        return self.image.y_uniform

    @property
    def uniform(self) -> bool:
        """Whether both axes are evenly spaced."""
        return self.image.uniform

    @property
    def pixel_size(self) -> tuple[float, float]:
        """Size of one pixel as ``(dy, dx)``, in the units of the axes."""
        return self.image.pixel_size

    @property
    def x_units(self) -> UnitLike | None:
        """Units of the x axis."""
        return self.image.x_units

    @property
    def y_units(self) -> UnitLike | None:
        """Units of the y axis."""
        return self.image.y_units

    @property
    def x_label(self) -> str | None:
        """Name of the x axis."""
        return self.image.x_label

    @property
    def y_label(self) -> str | None:
        """Name of the y axis."""
        return self.image.y_label

    @property
    def label(self) -> str | None:
        """Name of the quantity the values represent."""
        return self.image.label

    @property
    def units(self) -> UnitLike | None:
        """Units of the values."""
        return self.image.units


#: What :func:`register_ops` hands back: the view class when it was called with
#: one, or the decorator waiting for it.  Defined once the view exists, so the
#: alias is a real type rather than a string an annotation resolver would trip on.
OpRegistrar: TypeAlias = Callable[[type[ImageDataView]], type[ImageDataView]]


@dataclass(frozen=True)
class ImageOps(ImageDataView):
    """Provide image metadata and derivation helpers to custom processing views.

    Attributes
    ----------
    image : ImageData
        Measured scalar image in [y, x] order with its existing units and
        geometry.

    See Also
    --------
    register_ops : Install a custom view on images.

    Notes
    -----
    Subclasses implement one family of operations; on top of the image metadata
    forwarded by :class:`ImageDataView`, this adds the two helpers a family needs.

    Use derive to preserve metadata and record the operation when the result has
    compatible geometry.

    Examples
    --------
    Use a scalar image with values from 1 to 12.

    >>> from pynbodyext.imaging.image import ImageOps
    >>> ops = ImageOps(image)
    >>> assert ops.limits() == (1, 12) and ops.shape == image.shape
    """

    def derive(
        self, data: ArrayLike, op_name: str, params: dict[str, Any] | None = None, **overrides: Any
    ) -> ImageData:
        """Return a new image carrying *data*, recording *op_name* in ``.ops``.

        The one thing a capability family needs from this base: it keeps the image's
        geometry, units and labels, appends the operation to the provenance chain, and
        lets an operation of your own behave exactly like a built-in one.

        Parameters
        ----------
        data : array_like
            The new values.  They may change shape, but then you must pass the new
            grid yourself (see *overrides*).
        op_name : str
            Name of the operation as it should appear in ``.ops`` — by convention the
            free function that did the work (``"gaussian_smooth"``).
        params : dict, optional
            The arguments it was called with; entries that are ``None`` are dropped.
        **overrides
            Any image field to replace, e.g. ``x_edges``/``y_edges`` for a
            shape-changing operation, or ``label``.

        Returns
        -------
        ImageData
            The new image.

        Examples
        --------
        >>> class DoubleOps(ImageOps):  # doctest: +SKIP
        ...     def double(self):
        ...         return self.derive(2 * self.data, "double", {})
        >>> ImageData.register_ops("double", DoubleOps)  # doctest: +SKIP
        >>> img.double.double().ops[-1]  # doctest: +SKIP
        double()
        """
        return self.image._derived(data, op_name, params, **overrides)

    def limits(self) -> tuple[float, float]:
        """The value range this image would be drawn with.

        The ``(vmin, vmax)`` that :func:`~pynbodyext.imaging.image.smooth.normalize` and
        the drawing methods would use by default — handy for setting a colour scale or
        labelling a colour bar in a plugin.

        Returns
        -------
        tuple of float
            ``(vmin, vmax)`` over the finite values.

        Examples
        --------
        >>> image.process.smooth.limits()  # doctest: +SKIP
        (0.0, 42.0)
        """
        return value_limits(self.image.data)

    def kernel_scale(self) -> tuple[float, float] | None:
        """The image's ``pixel_size``, for kernel widths given in axis units.

        Returns
        -------
        tuple of float or None
            ``(dy, dx)`` when the bins are evenly spaced, and ``None`` when they are
            not — the signal that a kernel width has to be given in pixels.

        Examples
        --------
        >>> image.process.psf.kernel_scale()  # doctest: +SKIP
        (0.5, 0.5)
        """
        try:
            return self.image.pixel_size
        except ValueError:  # unevenly spaced bins: kernel widths fall back to pixels
            return None


@dataclass(frozen=True)
class MorphologyOps(ImageOps):
    """Measure Gini and M20 on a selected region of a scalar image.

    Attributes
    ----------
    image : ImageData
        Measured scalar image in [y, x] order with its existing units and
        geometry.

    See Also
    --------
    gini : Measure the same inequality statistic on a bare array.

    Notes
    -----
    Choose an explicit segmentation mask on the measured flux image. Gini describes
    inequality and M20 incorporates the spatial second moment of the brightest
    component. Display stretching changes both statistics.

    Examples
    --------
    For equal positive fluxes, the Gini coefficient vanishes.

    >>> from pynbodyext.imaging.image.morphology import MorphologyOps
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> v = MorphologyOps(ImageData(np.ones((3, 4))))
    >>> assert np.isclose(v.gini(), 0)
    """

    def _segment(self, mask: MaskLike) -> np.ndarray:
        selected = None if mask is None else aligned_values(mask)
        return validity_mask(self.data, selected)

    def gini(self, *, mask: MaskLike = None, surface_brightness: bool = False) -> float:
        """Measure the Gini coefficient with :func:`~pynbodyext.imaging.image.morphology.gini`.

        Parameters
        ----------
        mask : image-like of bool, optional
            Include finite pixels where True, including zero-valued pixels.
        surface_brightness : bool, default False
            True integrates surface brightness over each pixel's area.
            The default treats values as per-pixel flux.

        Returns
        -------
        float
            Inequality of absolute fluxes from zero to one. Requires two
            or more selected pixels and nonzero total absolute flux.

        Examples
        --------
        >>> image.process.morphology.gini(mask=galaxy)  # doctest: +SKIP
        """
        from ._morphology import gini

        return gini(self.image, self._segment(mask), surface_brightness)

    def m20(self, *, mask: MaskLike = None, surface_brightness: bool = False) -> float:
        """Measure the brightest pixels' moment around the flux centroid with :func:`~pynbodyext.imaging.image.morphology.m20`.

        Parameters
        ----------
        mask : image-like of bool, optional
            Include finite pixels where True. Selected fluxes must be non-negative.
        surface_brightness : bool, default False
            True integrates surface brightness over each pixel's area.
            The default treats values as per-pixel flux.

        Returns
        -------
        float
            Logarithmic moment fraction of pixels reaching 20% of the flux,
            including ties. The image needs compatible axes and positive
            total moment. A zero bright moment gives negative infinity.

        Examples
        --------
        >>> image.process.morphology.m20(mask=galaxy, surface_brightness=True)  # doctest: +SKIP
        """
        from ._morphology import m20

        return m20(self.image, self._segment(mask), surface_brightness)


@dataclass(frozen=True)
class ProcessOps(ImageDataView):
    """Access numerical image operations for smoothing, noise, composition and morphology.

    Attributes
    ----------
    image : ImageData
        Measured scalar image in [y, x] order with its existing units and
        geometry.

    See Also
    --------
    SmoothOps : Apply a local numerical filter.

    Notes
    -----
    An image has two entry points: :mod:`~pynbodyext.plot.image.display` for showing
    it, and this one for working on it.  The families stay separate inside —
    ``smooth``, ``psf``, ``noise``, ``compose``, ``adaptive``, ``morphology`` — so the kind of
    processing is visible in the call, while the top level stays two buckets wide::

        image.process.smooth.gaussian(fwhm=2)
        image.process.psf.convolve(fwhm=3)
        image.process.noise.poisson(exposure=0.1)
        image.process.compose(other)
        image.process.adaptive.bin(signal, target_nbins=200)
        image.process.morphology.m20(mask=segment)
        image.display.imshow(colorbar=True)

    Processing acts on scalar data before any display stretch. Derivations record
    their operation on the returned image.

    The processing view works on measured image values. For example, the morphology view uses
    selected finite pixels to measure flux concentration. For surface brightness enable area
    weighting to convert pixels to fluxes before taking the Gini coefficient.

    Examples
    --------
    Use a three-row, four-column ImageData and a unit-width box.

    >>> import numpy as np
    >>> from pynbodyext.imaging.image.data import ImageData
    >>> image = ImageData(np.arange(1.0, 13.0).reshape(3, 4), units="K")
    >>> from pynbodyext.imaging.image.ops import ProcessOps
    >>> v = ProcessOps(image)
    >>> m = v.smooth.box(size=1)
    >>> assert np.allclose(m.data, image.data) and len(m.ops) == len(image.ops) + 1

    >>> import numpy as np
    >>> from pynbodyext.imaging.image.data import ImageData
    >>> image = ImageData(np.array([[1.0, 2.0], [3.0, 4.0]]))
    >>> np.testing.assert_allclose(image.process.morphology.gini(), 1 / 3)
    """

    @property
    def smooth(self) -> SmoothOps:
        """Smoothing family: ``image.process.smooth.gaussian(fwhm=2)``."""
        from .smooth import SmoothOps  # local import: the family imports this module

        return SmoothOps(self.image)

    @property
    def psf(self) -> PsfOps:
        """Observational family: ``image.process.psf.convolve(fwhm=3)``."""
        from .psf import PsfOps

        return PsfOps(self.image)

    @property
    def noise(self) -> NoiseOps:
        """Noise family: ``image.process.noise.gaussian(snr=20)``."""
        from .noise import NoiseOps

        return NoiseOps(self.image)

    @property
    def compose(self) -> ComposeOps:
        """Stitching family: ``image.process.compose(other)``."""
        from pynbodyext.imaging._display import _compose

        return _compose(self.image)

    @property
    def adaptive(self) -> AdaptiveOps:
        """Adaptive binning: ``image.process.adaptive.bin(signal)``."""
        from .adaptive import AdaptiveOps

        return AdaptiveOps(self.image)

    @property
    def morphology(self) -> MorphologyOps:
        """Measure galaxy structure with ``gini`` and ``m20`` on a segmented image."""
        return MorphologyOps(self.image)


register_ops("process", ProcessOps)
