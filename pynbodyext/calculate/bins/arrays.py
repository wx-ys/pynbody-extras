"""The :class:`BinsArray` per-bin result array (a :class:`SimArray` subclass)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self, TypeVar

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.interfaces import make_node
from pynbodyext.calculate.nodes.post import PostNamespace
from pynbodyext.util._type import register_annotation_names
from pynbodyext.util.arrays import grid_context

from ._adapters import fields as _fields

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D

    from pynbodyext.imaging.image.data import ImageData

    from .archive import SavedBins
    from .profiles import ProfileData
    from .result import BinNDResult
    from .volumes import VolumeData
else:
    from typing import ForwardRef

    ImageData = ForwardRef("_fields.image_type()")
    ProfileData = ForwardRef("_fields.profile_type()")
    VolumeData = ForwardRef("make_node('volume_type')")


def _still_the_grid(array: Any, shape_bins: tuple[int, ...] | None) -> bool:
    """Reject changed shapes and non-contiguous views, including square transposes."""
    if shape_bins is None or tuple(array.shape) != tuple(shape_bins):
        return False
    return bool(array.flags.c_contiguous)


def _aligned(left: BinsArray, right: BinsArray) -> bool:
    if not left.shape_bins or left.shape_bins != right.shape_bins:
        return False
    if left.bins is right.bins:
        return True
    if left.axis_aliases != right.axis_aliases or grid_context(left.bins) != grid_context(right.bins):
        return False
    for a, b in zip(left.bins.axes, right.bins.axes, strict=True):
        if a.prop != b.prop or a.include_rightmost != b.include_rightmost or a.units != b.units:
            return False
        for lo, hi in ((a.mins, b.mins), (a.maxs, b.maxs)):
            if getattr(lo, "units", None) != getattr(hi, "units", None) or not np.array_equal(lo, hi):
                return False
    return True


def _check_grid_write(target: Any, source: Any) -> None:
    if isinstance(target, BinsArray) and target.shape_bins and isinstance(source, BinsArray):
        if source.shape_bins and not _aligned(target, source):
            raise ValueError("Cannot write values from different grids to a typed bin array.")


def _check_take_write(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    # np.take(a, indices, axis, out) and a.take(indices, axis, out) share a destination.
    _check_grid_write(args[3] if len(args) > 3 else kwargs.get("out"), args[0] if args else kwargs.get("a"))


def _as_bins_array(result: Any, source: BinsArray) -> Any:
    """Give a numpy result back the grid it was computed on, when it still is it.

    ``SimArray.__array_ufunc__`` finishes by re-viewing every result as a plain
    ``SimArray``, which is what dropped the type through ``+ - * /`` and
    ``in_units``.  The grid comes back only if the values are still the whole grid;
    the name and provenance do not, because the result is no longer that query.
    Results whose units pynbody gave up on (a plain ``ndarray`` out of an
    unregistered ``numpy`` function) are left alone: no units, no map.
    """
    if isinstance(result, BinsArray) or not isinstance(result, SimArray):
        return result
    if not source.shape_bins or not _still_the_grid(result, source._shape_bins):
        return result

    wrapped = result.view(type(source))
    wrapped._bins = source._bins
    wrapped._shape_bins = source._shape_bins
    wrapped._axis_aliases = source._axis_aliases
    return wrapped


if TYPE_CHECKING:
    # SimArray is untyped in supported pynbody wheels. Its implicit Any would
    # otherwise accept every misspelled method on every dimension.
    class _ArrayBase(np.ndarray[tuple[int, ...], np.dtype[Any]]):
        units: Any
        sim: Any

        def in_units(self, new_unit: Any, **context_overrides: Any) -> Self: ...
else:
    _ArrayBase = SimArray


class BinsArray(_ArrayBase):
    """A unit-bearing array of measured values aligned to a complete bin grid.

    Attributes
    ----------
    bins : BinNDResult or SavedBins
        Owning grid with the axis geometry and conversion context.
    name : str or None
        Query label when available. Arithmetic can clear the label.
    shape_bins : tuple of int
        Leading dimensions in bin order.
    provenance : dict
        Metadata for the measurement when recorded.
    axis_aliases : tuple of str
        Axis lookup names in storage order.
    grid : SimArray
        Values arranged over the original grid.

    See Also
    --------
    Field2D : Use image operations on a complete scalar map.

    Notes
    -----
    In C order the last axis varies fastest. Use grid or reshape_bins for the grid
    view and np.asarray(field).ravel() for flat values. Scalar one-, two- and
    three-dimensional fields provide dimension-specific operations.

    Arithmetic over the full grid keeps the geometry but drops the query name.
    Unit conversion retains the label. A slice, reshape or transpose loses its
    guarantee of alignment. Reductions such as sum return a SimArray without grid
    operations.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import BinsArray, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> grid = x(sim)
    >>> field = grid["mass.sum"]
    >>> assert isinstance(field, BinsArray)
    >>> assert field.axis_aliases == ("x",)
    >>> np.testing.assert_allclose(field.grid, [4, 5])
    >>> np.testing.assert_allclose(field / grid["count"], [2, 5])
    """

    __slots__ = ["_bins", "_name", "_field", "_mode", "_shape_bins", "_axis_aliases", "_provenance"]
    _needs_grid_identity = True

    _bins: Any  # set by __new__; kept Any for numpy __array_finalize__ quirks
    _name: str | None
    _field: str | None
    _mode: str | None
    _shape_bins: tuple[int, ...] | None
    _axis_aliases: tuple[str, ...] | None
    _provenance: dict[str, Any]

    def __new__(
        cls,
        bins: BinNDResult | SavedBins,
        values: Any,
        *,
        name: str | None = None,
        field: str | None = None,
        mode: str | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> BinsArray:
        # Public construction isolates the result from caller-owned arrays.
        return cls._from_values(bins, values, name=name, field=field, mode=mode, provenance=provenance, copy=True)

    @classmethod
    def _from_values(
        cls,
        bins: BinNDResult | SavedBins,
        values: Any,
        *,
        name: str | None,
        field: str | None,
        mode: str | None,
        copy: bool,
        provenance: dict[str, Any] | None = None,
    ) -> BinsArray:
        shape_bins = tuple(bins.shape_bins)
        # Reshape flat values to ND grid shape.
        # Arrays of shape (nbins, *extra) are reshaped to (*shape_bins, *extra)
        # so that per-bin 2-D results (e.g. multi_index, cell_widths) work correctly.
        arr = np.asarray(values)
        if arr.shape[: len(shape_bins)] != shape_bins:
            nbins = int(np.prod(shape_bins))
            if arr.ndim > 1 and arr.shape[0] == nbins:
                arr = arr.reshape((*shape_bins, *arr.shape[1:]))
            else:
                arr = arr.reshape(shape_bins)
        # A map over the grid is stored the way the grid is: C-order.  Everything
        # downstream relies on it — see `_still_the_grid`, which uses contiguity to
        # tell a transposed or flipped *view* from the grid itself.
        arr = np.ascontiguousarray(arr)
        target = cls
        if cls is BinsArray and arr.shape == shape_bins:
            target = _FIELD_TYPES.get(len(shape_bins), cls)
        obj = SimArray.__new__(target, arr, copy=copy)
        # Preserve units and sim from the source array so that BinsArray
        # retains unit-tracking when wrapping a SimArray/IndexedSimArray.
        if hasattr(values, "units") and values.units is not None:
            obj.units = values.units
        if hasattr(values, "sim") and values.sim is not None:
            obj.sim = values.sim
        obj._bins = bins
        obj._name = name
        obj._field = field
        obj._mode = mode
        obj._shape_bins = shape_bins
        obj._axis_aliases = tuple(axis.alias for axis in bins.axes)
        obj._provenance = provenance or {}
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        super().__array_finalize__(obj)
        if obj is None:
            return
        self._bins = getattr(obj, "_bins", None)
        self._name = getattr(obj, "_name", None)
        self._field = getattr(obj, "_field", None)
        self._mode = getattr(obj, "_mode", None)
        self._shape_bins = getattr(obj, "_shape_bins", None)
        self._axis_aliases = getattr(obj, "_axis_aliases", None)
        self._provenance = getattr(obj, "_provenance", {})
        # numpy routes every view here — a slice, a reshape, a transpose.  Only one
        # that is still the whole grid is still a map; the rest is plain values that
        # happen to have come from bins.
        if not _still_the_grid(self, self._shape_bins) or not _still_the_grid(obj, self._shape_bins):
            self._forget_grid()

    def __getitem__(self, key: Any) -> Any:
        """Keep grid metadata only for views that preserve cell order."""
        result = super().__getitem__(key)
        if (
            isinstance(result, BinsArray)
            and result._shape_bins
            and not np.shares_memory(np.asarray(self), np.asarray(result))
        ):
            result._forget_grid()
        return result

    def __setitem__(self, key: Any, value: Any) -> None:
        _check_grid_write(self, value)
        super().__setitem__(key, value)

    def take(self, *args: Any, **kwargs: Any) -> Any:
        """Select values by index without claiming the original grid geometry."""
        _check_take_write((self, *args), kwargs)
        result = super().take(*args, **kwargs)
        if isinstance(result, BinsArray):
            result._forget_grid()
        return result

    def _forget_grid(self) -> None:
        """Drop the bin grid: this value is not a map over it any more."""
        self._bins = None
        self._shape_bins = None
        self._axis_aliases = None
        self._name = None
        self._field = None
        self._mode = None
        self._provenance = {}

    def __array_ufunc__(self, ufunc: Any, method: Any, *inputs: Any, **kwargs: Any) -> Any:
        outputs = (inputs[0],) if method == "at" else kwargs.get("out", ())
        mixed = any(isinstance(x, BinsArray) and x is not self and not _aligned(self, x) for x in (*inputs, *outputs))
        if mixed and any(isinstance(x, BinsArray) and x.shape_bins for x in outputs):
            raise ValueError("Cannot write values from different grids to a typed bin array.")
        result = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
        return result if mixed else _as_bins_array(result, self)

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
        if func is np.copyto:
            _check_grid_write(args[0] if args else kwargs.get("dst"), args[1] if len(args) > 1 else kwargs.get("src"))
        elif func is np.take:
            _check_take_write(args, kwargs)
        result = super().__array_function__(func, types, args, kwargs)
        if isinstance(result, tuple):
            return tuple(_as_bins_array(item, self) for item in result)
        return _as_bins_array(result, self)

    def in_units(self, new_unit: Any, **context_overrides: Any) -> Self:
        """Return this query in other units — the same query, so the same map.

        A computed-on array keeps only the grid (``(mass / count).name`` is not a
        query), but a unit conversion is the query itself, so its name, field and
        provenance survive::

            bins2d["mass.sum"].in_units("kg").image.draw(colorbar=True)
        """
        if self._bins is not None and hasattr(self._bins, "conversion_context"):
            context_overrides = {**self._bins.conversion_context, **context_overrides}
        converted = super().in_units(new_unit, **context_overrides)
        if isinstance(converted, BinsArray):
            converted._name = self._name
            converted._field = self._field
            converted._mode = self._mode
            converted._provenance = dict(self._provenance)
        return converted

    @property
    def bins(self) -> BinNDResult | SavedBins:
        """Return the live or saved bin grid that owns this field."""
        return self._bins

    @property
    def name(self) -> str | None:
        """Return the array's query or display name when available."""
        return self._name

    @property
    def field(self) -> str | None:
        """Return the source field identifier if the measurement records one."""
        return self._field

    @property
    def mode(self) -> str | None:
        """Return the reduction or measurement mode recorded for this array."""
        return self._mode

    @property
    def provenance(self) -> dict[str, Any]:
        """Return a shallow copy of the field's provenance mapping."""
        return dict(self._provenance)

    @property
    def shape_bins(self) -> tuple[int, ...]:
        """The bin grid's shape, or ``()`` once this array is no longer that grid.

        The check is lazy rather than only in :meth:`__array_finalize__` because
        numpy finishes a transpose *after* calling it, so ``a.T`` arrives there
        still wearing the untransposed shape; by the time anyone asks, it is final.
        """
        shape_bins = self._shape_bins
        if shape_bins is None or not _still_the_grid(self, shape_bins):
            return ()
        return tuple(shape_bins)

    @property
    def axis_aliases(self) -> tuple[str, ...]:
        """The bin axes' aliases, or ``()`` once this array is no longer that grid."""
        axis_aliases = self._axis_aliases
        if axis_aliases is None or not _still_the_grid(self, self._shape_bins):
            return ()
        return tuple(axis_aliases)

    @property
    def grid(self) -> np.ndarray:
        """Return the values reshaped to the N-D bin grid."""
        return np.asarray(self).reshape(self._require_grid("grid").shape_bins)

    def _require_grid(self, what: str) -> BinNDResult | SavedBins:
        """The owning result, or a clear refusal if this is not a map any more.

        Slicing, reshaping or transposing a :class:`BinsArray` drops the grid (see
        :meth:`_forget_grid`), because the values are no longer laid out over the
        bin edges.  Saying so beats the reshape error that ``grid`` and ``image``
        used to raise from underneath.
        """
        if self._bins is None or not _still_the_grid(self, self._shape_bins):
            raise ValueError(
                f"{what} needs a per-bin array, and this one is no longer the whole bin grid — it was "
                "sliced, reshaped, transposed, or reduced.  Ask the result for the query again, e.g. "
                "bins2d['mass.sum'], and compute on the answer from there."
            )
        return self._bins

    def _field_payload(self) -> dict[str, Any]:
        return make_node("encode_field", self)

    def _profile(self) -> ProfileData:
        """Build a single-column profile from this field and its one-dimensional grid."""
        grid = self._require_grid("profile")
        return _fields.profile_type().from_columns(grid, {self.name or "value": self})

    def _image(self) -> ImageData:
        """This query as an image, ready for :mod:`pynbodyext.imaging.image`.

        The values are laid out ``(x, y)`` here and transposed into the image
        convention of rows ``= y``, columns ``= x``, carrying the bin edges, units
        and axis names along::

            bins2d["mass.sum"].image.display.imshow(colorbar=True)
            bins2d["vz.mean"].image.display.contour(ax=ax, levels=[-100, 0, 100])

        The drawing itself lives in :mod:`pynbodyext.imaging.image`, which is imported
        lazily so that the calculator layer needs no matplotlib to run.

        Returns
        -------
        ImageData
            The image, with the geometry of this bin grid.

        Raises
        ------
        ValueError
            If the result does not have exactly two bin axes, or if this array is
            no longer the whole bin grid.
        """
        self._require_grid("image")
        return _fields.image_type().from_bins_array(self)

    if not TYPE_CHECKING:
        # Retain the original runtime descriptors and their geometry errors.
        image = property(_image)
        profile = property(_profile)

    def reshape_bins(self, copy: bool = False) -> np.ndarray:
        """Return a view (or a copy when ``copy=True``) reshaped to the bin grid.

        Parameters
        ----------
        copy : bool, default: False
            Whether to return a copy.

        Returns
        -------
        np.ndarray
            The values reshaped to ``self.shape_bins``.

        Examples
        --------
        >>> mass_sum.reshape_bins()
        array([3.,  7., 11.])
        """
        arr: np.ndarray = np.asarray(self)
        if copy:
            arr = arr.copy()
        return arr.reshape(self._require_grid("reshape_bins").shape_bins)

    def plot(self, ax: Axes | None = None, **kwargs: Any) -> list[Line2D]:
        """Plot this 1-D per-bin array against the first axis's bin centers.

        Parameters
        ----------
        ax:
            Matplotlib axes object.  A new figure/axes is created if ``None``.
        **kwargs:
            Extra keyword arguments forwarded to :meth:`matplotlib.axes.Axes.plot`.

        Returns
        -------
        list[Line2D]
            The line objects returned by ``ax.plot`` (one line for a 1-D array).

        Raises
        ------
        ValueError
            If the owning result is not one-dimensional.

        Examples
        --------
        >>> mass_sum.plot()  # new figure
        >>> import matplotlib.pyplot as plt
        >>> fig, ax = plt.subplots()
        >>> lines = mass_sum.plot(ax=ax)
        >>> len(lines)
        1
        """
        import matplotlib.pyplot as plt

        bins = self._require_grid("plot")
        if bins.ndim != 1:
            raise ValueError("BinsArray.plot requires a one-dimensional bin result.")

        if ax is None:
            _, ax = plt.subplots()
        x = np.asarray(bins.centers)
        y: np.ndarray = np.asarray(self)
        return ax.plot(x, y, **kwargs)


class Field1D(BinsArray):
    """A unit-bearing scalar curve on one complete bin axis.

    Attributes
    ----------
    bins : BinNDResult or SavedBins
        Owning grid with the axis geometry and conversion context.
    name : str or None
        Query label when available. Arithmetic can clear the label.
    shape_bins : tuple of int
        Leading dimensions in bin order.
    provenance : dict
        Metadata for the measurement when recorded.
    profile : ProfileData
        Detached bin centres, boundaries and measured values.

    See Also
    --------
    ProfileData : Fit or compare detached curves.

    Notes
    -----
    One entry corresponds to one interval. A midpoint describes the bin geometry,
    while the value depends on its measurement. The profile retains both edges to
    represent non-contiguous intervals.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import Field1D, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> grid = x(sim)
    >>> field = grid["mass.sum"]
    >>> assert isinstance(field, Field1D)
    >>> np.testing.assert_allclose(field.profile.x, [0.5, 1.5])
    >>> np.testing.assert_allclose(field.profile.y, [4, 5])
    """

    __slots__ = ()

    @property
    def profile(self) -> ProfileData:
        """Return the detached curve for a fit or another profile operation."""
        return self._profile()


class Field2D(BinsArray):
    """A unit-bearing scalar map in two-dimensional bin order.

    Attributes
    ----------
    bins : BinNDResult or SavedBins
        Owning grid with the axis geometry and conversion context.
    name : str or None
        Query label when available. Arithmetic can clear the label.
    shape_bins : tuple of int
        Leading dimensions in bin order.
    provenance : dict
        Metadata for the measurement when recorded.
    image : ImageData
        Oriented data with physical pixel boundaries in image order.

    See Also
    --------
    BinsArray : Inspect the owning grid and measurement metadata.

    Notes
    -----
    A grid field has shape (nx, ny). The image adapter transposes the values into
    (ny, nx) for horizontal x and vertical y. Pass masks in the order required by
    the receiving operation.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import Field2D, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> field = (x @ y)(sim)["mass.sum"]
    >>> assert isinstance(field, Field2D)
    >>> assert field.shape_bins == (2, 1)
    >>> np.testing.assert_allclose(field.image.data, [[4, 5]])
    """

    __slots__ = ()

    @property
    def image(self) -> ImageData:
        """Return this oriented scalar map with its pixel geometry."""
        return self._image()

    @property
    def post(self) -> PostNamespace:
        """Apply a registered field operation in the original bin order."""
        return PostNamespace.for_field(self)

    def covering_fraction(
        self, threshold: Any, radial_edges: Any, *, mask: Any = None, pa_deg: float = 0.0, half_angle_deg: float = 90.0
    ) -> dict[str, SimArray]:
        """Measure coverage on a column-density field without transposing its grid."""
        return self.post.covering_fraction(
            threshold=threshold, radial_edges=radial_edges, mask=mask, pa_deg=pa_deg, half_angle_deg=half_angle_deg
        )


class Field3D(BinsArray):
    """A unit-bearing scalar field on a three-dimensional bin grid.

    Attributes
    ----------
    bins : BinNDResult or SavedBins
        Owning grid with the axis geometry and conversion context.
    name : str or None
        Query label when available. Arithmetic can clear the label.
    shape_bins : tuple of int
        Leading dimensions in bin order.
    provenance : dict
        Metadata for the measurement when recorded.
    volume : VolumeData
        Detached Cartesian data with physical edges in kpc.

    See Also
    --------
    Field2D : Work with a two-dimensional measurement.

    Notes
    -----
    Use three spatial axes for volume operations. A mass sum per cell and a volume
    density have different units. For a line integral yielding a surface density,
    project a density field. The volume adapter retains grid axis order.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import Field3D, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> field = (x @ y @ z)(sim)["mass.sum"]
    >>> assert isinstance(field, Field3D)
    >>> assert field.volume.axes == ("x", "y", "z")
    >>> np.testing.assert_allclose(field[:, 0, 0], [4, 5])
    """

    __slots__ = ()

    @property
    def volume(self) -> VolumeData:
        """Detach this scalar field with physical Cartesian edges in bin order."""
        return make_node("volume_type").from_fields(values=self)


_FIELD_TYPES: dict[int, type[BinsArray]] = {1: Field1D, 2: Field2D, 3: Field3D}
_FieldT = TypeVar("_FieldT", bound=BinsArray)

register_annotation_names(BinsArray=BinsArray)
