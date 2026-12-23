"""Adaptive binning of a noisy map by signal strength.

A fine regular grid (a ``BinND`` map, an SPH render, a tessellation) shows a
quantity per pixel — say ``vz.mean`` — that is noisy where little mass sits and
clean where there is a lot.  Instead of smoothing over that uneven noise, this
module merges pixels into regions of comparable *capacity* with PowerBin
(Cappellari 2025, MNRAS 544, 1432: adaptive binning with centroidal power
diagrams, the modern successor of Voronoi binning), and paints every pixel with
the value of its region::

    from pynbodyext.imaging import image

    binned = image.adaptive_map_from_bins(bins2d, "vz.mean", "mass.sum", target_nbins=200)
    binned.display.draw(cmap="sauron", symmetric=True)

The capacity is the signal itself (``mass.sum``), or ``(signal / noise)**2`` when
a noise map is supplied.  Pixels that carry no signal — empty bins (``NaN``),
masked pixels, or everything below ``min_signal`` — are left out of the binning
and stay transparent in the figure, so the result is exactly the "high-signal"
map: the faint outskirts are not painted with noise.

The tessellation itself is built in grid-cell space rather than in the units of
the axes, so it stays meaningful when the two axes are not commensurable (``kpc``
against ``K``) or when the bins are unevenly spaced: a region that looks compact
in the figure is compact, whatever the units say.

PowerBin is an optional dependency: install it with ``pip install
pynbodyext[image]``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.util.deps import POWERBIN_AVAILABLE

from ._arrays import aligned_mask, aligned_values, bin_centers, resolve_edges, shape_hint, typical_width
from .ops import ImageDataView, ImageOps

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from pynbodyext.calculate.bins.result import BinNDResult
    from pynbodyext.imaging._display import DisplayOps
    from pynbodyext.util._type import UnitLike

    from ._types import MapLike, MaskLike
    from .data import ImageData

__all__ = ["AdaptiveMap", "AdaptiveOps", "adaptive_bin_map", "adaptive_map_from_bins"]

_METHODS = ("mean", "median", "sum", "weighted")


@dataclass(frozen=True)
class AdaptiveMap(ImageDataView):
    """Store an adaptive image, one bin assignment per pixel and one measurement per bin.

    Attributes
    ----------
    image : ImageData
        The painted map: every binned pixel carries its bin's value, unbinned
        pixels stay non-finite.  ``.value``, ``.extent``, ``.x_edges`` … are
        shortcuts to it.
    value : numpy.ndarray
        The painted map, per pixel: its bin's value, and non-finite outside the
        binned region.  Also available as ``.data``.
    bin_num : numpy.ndarray of int
        Bin index of every pixel, ``-1`` outside the binned region.
    bin_value, bin_capacity, bin_count, bin_signal : numpy.ndarray
        Per-bin value, capacity, pixel count and total signal.
    xybin : numpy.ndarray
        ``(n_bins, 2)`` centres of the bins, in the units of the two axes.
    rbin : numpy.ndarray
        Effective radius of each bin.  The tessellation is built in cell space, so
        this is a cell count scaled by the typical bin width: exact for evenly
        spaced axes, indicative when the two axes have very different scales.
    mask : numpy.ndarray of bool
        Pixels that were binned.
    target_capacity : float
        Capacity each bin was asked to reach.
    method : str
        How the per-bin value was aggregated.
    rms_frac : float
        Percent scatter of the achieved bin capacities (from PowerBin).
    label, units : str, object
        Description and units of ``value``, taken from ``image``.

    See Also
    --------
    adaptive_bin_map : Construct the partition from measured arrays.

    Notes
    -----
    The painted map is an ordinary :class:`~pynbodyext.imaging.image.data.ImageData`
    (``.image``), so it keeps the geometry, units and labels of the grid it was
    binned from and can be processed further; the attributes below describe the
    partition itself.

    Two names reach the painted values, and they are the same array: :attr:`value`,
    which is what this class calls it, and :attr:`data`, which every view of an image
    exposes (see :class:`~pynbodyext.imaging.image.ops.ImageDataView`).  Use ``value``
    when you are thinking about the binning, ``data`` when you are feeding the map
    into something that takes any image.

    Compare per-bin estimates using bin_value. Counting repeated painted pixels
    weights larger groups more heavily. The optional PowerBin implementation is
    needed to create the partition.

    Examples
    --------
    With PowerBin installed, partition a constant signal and check the assigned
    pixel count.

    >>> from pynbodyext.imaging.image import AdaptiveMap
    >>> import numpy as np
    >>> from pynbodyext.imaging.image.adaptive import adaptive_bin_map
    >>> a = np.ones((20, 20))
    >>> m = adaptive_bin_map(a, a, target_nbins=4)
    >>> assert isinstance(m, AdaptiveMap) and m.bin_count.sum() == 400
    """

    image: ImageData
    bin_num: np.ndarray
    bin_value: np.ndarray
    bin_capacity: np.ndarray
    bin_count: np.ndarray
    bin_signal: np.ndarray
    xybin: np.ndarray
    rbin: np.ndarray
    mask: np.ndarray
    target_capacity: float
    method: str
    rms_frac: float

    @property
    def value(self) -> np.ndarray:
        """The painted map: each pixel carries its bin's value, ``NaN`` where unbinned.

        The canonical name here — ``.data`` is the same array under the name every
        view of an image uses.

        Examples
        --------
        >>> binned.value.shape == binned.image.shape  # doctest: +SKIP
        True
        >>> np.isnan(binned.value[~binned.mask]).all()  # doctest: +SKIP
        True
        """
        return self.data

    @property
    def n_bins(self) -> int:
        """Number of bins."""
        return int(self.bin_value.size)

    @property
    def single(self) -> np.ndarray:
        """Mask of bins that hold a single pixel (their value is not an average)."""
        return self.bin_count <= 1

    def to_image_data(self) -> ImageData:
        """The painted map as an :class:`~pynbodyext.imaging.image.data.ImageData`.

        This is the image the binned values were painted onto; because it is an
        ordinary image, it can be smoothed, stretched or composited like any other.
        """
        return self.image

    @property
    def display(self) -> DisplayOps:
        """Display family of the painted map: ``binned.display.imshow(...)``."""
        return self.image.display


def _aggregate(
    values: np.ndarray, bin_num: np.ndarray, weights: np.ndarray, n_bins: int, method: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the value and pixel count of each bin."""
    counts = np.bincount(bin_num, minlength=n_bins)
    if method in ("mean", "sum"):
        totals = np.bincount(bin_num, weights=values, minlength=n_bins)
        reduced = totals / counts if method == "mean" else totals
    elif method == "weighted":
        reduced = np.bincount(bin_num, weights=weights * values, minlength=n_bins) / np.bincount(
            bin_num, weights=weights, minlength=n_bins
        )
    else:
        order = np.argsort(bin_num, kind="stable")
        starts = np.searchsorted(bin_num[order], np.arange(n_bins))
        ends = np.append(starts[1:], len(order))
        sorted_values = values[order]
        reduced = np.array([np.median(sorted_values[start:end]) for start, end in zip(starts, ends, strict=True)])
    return reduced, counts


def _resolve_target(
    *,
    target_capacity: float | None,
    target_signal: float | None,
    target_nbins: int | None,
    total_capacity: float,
    has_noise: bool,
) -> float:
    """Turn the requested target resolution into one capacity value."""
    given = {"target_capacity": target_capacity, "target_signal": target_signal, "target_nbins": target_nbins}
    requested = [name for name, value in given.items() if value is not None]
    if len(requested) != 1:
        raise ValueError(
            "Pass exactly one of target_capacity, target_signal or target_nbins "
            f"(got {', '.join(requested) if requested else 'none'})."
        )
    if target_capacity is not None:
        capacity = float(target_capacity)
    elif target_signal is not None:
        if has_noise:
            raise ValueError(
                "target_signal is ambiguous once a noise map is given "
                "(capacity is (S/N)^2); pass target_capacity = (S/N)^2 instead."
            )
        capacity = float(target_signal)
    else:
        assert target_nbins is not None  # guaranteed by the check above
        if target_nbins < 1:
            raise ValueError(f"target_nbins must be positive, got {target_nbins!r}.")
        capacity = total_capacity / float(target_nbins)
    if capacity <= 0.0:
        raise ValueError(f"target capacity must be positive, got {capacity!r}.")
    return capacity


def _cell_coordinates(valid: np.ndarray) -> np.ndarray:
    """Centres of selected cells in the same row-major order as boolean indexing.

    The power diagram is built in cell space rather than in the units of the
    axes, because the two axes need not be commensurable (``kpc`` against ``K``):
    in cell space a bin that looks round in the figure is round, whatever units
    the axes carry.
    """
    rows, cols = np.nonzero(valid)
    coordinates = np.empty((rows.size, 2), dtype=float)
    np.add(cols, 0.5, out=coordinates[:, 0])
    np.add(rows, 0.5, out=coordinates[:, 1])
    return coordinates


def _to_axis_units(cell_positions: np.ndarray, edges: np.ndarray | None, count: int) -> np.ndarray:
    """Map positions given in cell units onto the axis the bin edges describe."""
    if edges is None:
        return np.asarray(cell_positions, dtype=float)
    return np.interp(cell_positions, bin_centers(None, count), bin_centers(edges, count))


def adaptive_bin_map(
    value: MapLike,
    signal: MapLike,
    *,
    noise: MapLike | None = None,
    target_capacity: float | None = None,
    target_signal: float | None = None,
    target_nbins: int | None = None,
    mask: MaskLike = None,
    min_signal: float | None = None,
    method: str = "mean",
    extent: tuple[float, float, float, float] | None = None,
    x_edges: ArrayLike | None = None,
    y_edges: ArrayLike | None = None,
    x_units: UnitLike | None = None,
    y_units: UnitLike | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    regul: bool = True,
    maxiter: int = 50,
    verbose: int = 0,
    label: str | None = None,
    units: UnitLike | None = None,
) -> AdaptiveMap:
    """Bin a 2-D map into regions of comparable signal, PowerBin-style.

    Parameters
    ----------
    value : array_like
        The quantity to display (e.g. ``vz.mean`` from a ``BinND`` result).
        Non-finite pixels are not binned.
    signal : array_like
        Signal strength driving the binning (e.g. ``mass.sum``); the capacity of
        a bin is its total signal, so each bin reaches the same signal.
    noise : array_like, optional
        Per-pixel noise; when given, capacity becomes ``(signal / noise) ** 2``,
        the usual ``(S/N)**2``.
    target_capacity, target_signal, target_nbins :
        How to fix the bin size.  Give exactly one: the capacity per bin, the
        total signal per bin (equivalent when there is no ``noise``), or the
        number of bins to aim for.
    mask : array_like of bool, optional
        Restrict the binning to these pixels; the rest stay unbinned.
    min_signal : float, optional
        Drop pixels fainter than this — the "only show the high-signal region"
        switch.
    method : {"mean", "median", "sum", "weighted"}, default: "mean"
        How the pixels of a bin are reduced to the bin value; ``"weighted"``
        weights pixels by their capacity.
    extent : (float, float, float, float), optional
        ``(xmin, xmax, ymin, ymax)`` of an evenly spaced map.  When given,
        ``xybin``/``rbin`` are in these coordinates instead of pixels.
    x_edges, y_edges : array_like, optional
        Bin edges of the map, for a grid that is not evenly spaced (logarithmic,
        quantile, or explicit edges).  Give both or neither; takes precedence
        over *extent*.
    x_units, y_units : object, optional
        Units of the two axes, which may differ.
    x_label, y_label : str, optional
        Names of the two axes.
    regul : bool, default: True
        Let PowerBin regularise the bin shapes (off means accretion only).
    maxiter : int, default: 50
        Maximum regularisation iterations.
    verbose : int, default: 0
        PowerBin verbosity; the default keeps the library quiet.
    label, units : str, object, optional
        Stored on the result for labelling.

    Returns
    -------
    AdaptiveMap
        The binned map, its per-bin statistics and its geometry.

    See Also
    --------
    adaptive_map_from_bins : Assemble registered maps from typed bin queries.

    Notes
    -----
    PowerBin groups pixels in cell coordinates using additive capacity. When noise
    is supplied the individual squared signal-to-noise ratios add. This convention
    assumes independent contributions. A weighted output uses these capacities as
    weights. A requested bin count is approximate.

    Examples
    --------
    Use PowerBin on uniform velocity and mass maps.

    >>> from pynbodyext.imaging.image.adaptive import adaptive_bin_map
    >>> import numpy as np
    >>> velocity, mass = np.ones((20, 20)), np.ones((20, 20))
    >>> binned = adaptive_bin_map(velocity, mass, target_nbins=4)
    >>> assert binned.n_bins > 0 and np.allclose(binned.bin_value, 1)
    """
    if method not in _METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {', '.join(_METHODS)}.")
    if not POWERBIN_AVAILABLE:
        raise ImportError(
            "Adaptive binning needs the optional dependency 'powerbin'. "
            "Install it with 'pip install pynbodyext[image]' (or 'pip install powerbin')."
        )
    from powerbin import PowerBin

    from .data import ImageData  # local import: data.py composes this module

    values = aligned_values(value)
    signals = aligned_values(signal)
    if signals.shape != values.shape:
        raise ValueError(shape_hint(values.shape, signals.shape, name="signal"))
    if noise is None:
        capacity = signals
    else:
        noise_array = aligned_values(noise)
        if noise_array.shape != values.shape:
            raise ValueError(shape_hint(values.shape, noise_array.shape, name="noise"))
        if np.any(noise_array <= 0.0):
            raise ValueError("noise must be positive everywhere.")
        capacity = (signals / noise_array) ** 2

    valid = np.isfinite(values) & np.isfinite(capacity) & (capacity > 0.0)
    if mask is not None:
        extra = np.asarray(mask, dtype=bool)
        if extra.shape != values.shape:
            raise ValueError(f"mask must have shape {values.shape}, got {extra.shape}.")
        valid &= extra
    if min_signal is not None:
        valid &= signals >= float(min_signal)
    if not valid.any():
        raise ValueError("No pixels left to bin; check mask, min_signal and the input maps.")

    # Keep only selected capacities, ordered like the coordinates and values.
    capacity = capacity[valid]
    target = _resolve_target(
        target_capacity=target_capacity,
        target_signal=target_signal,
        target_nbins=target_nbins,
        total_capacity=float(capacity.sum()),
        has_noise=noise is not None,
    )

    grid_x, grid_y = resolve_edges(values.shape, extent=extent, x_edges=x_edges, y_edges=y_edges)
    coordinates = _cell_coordinates(valid)
    with warnings.catch_warnings():
        # PowerBin reports the scatter of its bin capacities; with a single bin
        # (or when every bin holds one pixel) that scatter is undefined and
        # numpy warns.  The outcome is still well defined, so the warning is noise.
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="invalid value encountered in scalar divide", category=RuntimeWarning)
        # The solver can mutate its input. Keep the original weights for aggregation.
        binned = PowerBin(
            coordinates, capacity.copy(), target, pixelsize=1.0, verbose=verbose, regul=regul, maxiter=maxiter
        )
    n_bins = int(binned.rbin.size)
    bin_num = np.asarray(binned.bin_num, dtype=int)
    cell_width = 0.5 * (typical_width(grid_x) + typical_width(grid_y))
    xybin = np.column_stack(
        [
            _to_axis_units(binned.xybin[:, 0], grid_x, values.shape[1]),
            _to_axis_units(binned.xybin[:, 1], grid_y, values.shape[0]),
        ]
    )

    painted_bins = np.full(values.shape, -1, dtype=int)
    painted_bins[valid] = bin_num
    bin_value, bin_count = _aggregate(values[valid], bin_num, capacity, n_bins, method)
    painted = np.full(values.shape, np.nan)
    painted[valid] = bin_value[bin_num]
    return AdaptiveMap(
        image=ImageData(
            painted,
            x_edges=grid_x,
            y_edges=grid_y,
            x_units=x_units,
            y_units=y_units,
            x_label=x_label,
            y_label=y_label,
            label=label,
            units=units,
        ),
        bin_num=painted_bins,
        bin_value=bin_value,
        bin_capacity=np.asarray(binned.bin_capacity, dtype=float),
        bin_count=bin_count,
        bin_signal=np.bincount(bin_num, weights=capacity if noise is None else signals[valid], minlength=n_bins),
        xybin=xybin,
        rbin=np.asarray(binned.rbin, dtype=float) * cell_width,
        mask=valid,
        target_capacity=target,
        method=method,
        rms_frac=float(binned.rms_frac),
    )


def adaptive_map_from_bins(
    bins: BinNDResult, value: str, signal: str, *, noise: str | None = None, **kwargs: Any
) -> AdaptiveMap:
    """Adaptively bin one query of a :class:`BinNDResult` against another.

    Parameters
    ----------
    bins : BinNDResult
        A 2-D binned result.
    value, signal : str
        Queries for the quantity to display and the signal driving the binning,
        e.g. ``"vz.mean"`` and ``"mass.sum"``.
    noise : str, optional
        Query for a per-bin noise map, turning the capacity into ``(S/N)**2``.
    **kwargs : keyword arguments
        Forwarded to :func:`adaptive_bin_map`.

    Returns
    -------
    AdaptiveMap
        The binned map, with the axes' physical extent attached.

    See Also
    --------
    adaptive_bin_map : Supply detached arrays for the same partition.

    Notes
    -----
    Both typed fields are transposed from bin order to [y, x]. Choose a common
    selection and a positive capacity. The optional PowerBin package builds the
    spatial partition.

    Examples
    --------
    Use a measured 20 by 20 bins2d with unit mass in each cell and vz equal to 2
    everywhere.

    >>> from pynbodyext.imaging.image.adaptive import adaptive_map_from_bins
    >>> import numpy as np
    >>> binned = adaptive_map_from_bins(bins2d, "vz.mean", "mass.sum", target_nbins=4)
    >>> assert np.allclose(binned.bin_value, 2)
    """
    from .data import ImageData  # local import: data.py composes this module

    value_image = ImageData.from_bins(bins, value)  # rejects anything but a 2-D result
    kwargs.setdefault("x_edges", value_image.x_edges)
    kwargs.setdefault("y_edges", value_image.y_edges)
    kwargs.setdefault("x_units", value_image.x_units)
    kwargs.setdefault("y_units", value_image.y_units)
    kwargs.setdefault("x_label", value_image.x_label)
    kwargs.setdefault("y_label", value_image.y_label)
    kwargs.setdefault("label", value_image.label)
    kwargs.setdefault("units", value_image.units)
    if noise is not None:
        kwargs.setdefault("noise", aligned_values(ImageData.from_bins(bins, noise)))
    return adaptive_bin_map(aligned_values(value_image), aligned_values(ImageData.from_bins(bins, signal)), **kwargs)


@dataclass(frozen=True)
class AdaptiveOps(ImageOps):
    """Partition a scalar image into spatial bins using a signal or noise map.

    Attributes
    ----------
    image : ImageData
        Measured scalar image in [y, x] order with its existing units and
        geometry.

    See Also
    --------
    adaptive_bin_map : Pass detached values and signal arrays directly.

    Notes
    -----
    A single adaptive estimate is repeated over the pixels in its bin. A target
    number of bins sets an approximate capacity. Creating the tessellation requires
    PowerBin.

    Examples
    --------
    With PowerBin installed, bin a constant image against unit signal.

    >>> from pynbodyext.imaging.image.adaptive import AdaptiveOps
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> a = np.ones((20, 20))
    >>> v = AdaptiveOps(ImageData(a))
    >>> m = v.bin(a, target_nbins=4)
    >>> assert np.allclose(m.bin_value, 1)
    """

    def bin(
        self,
        signal: MapLike,
        *,
        noise: MapLike | None = None,
        target_capacity: float | None = None,
        target_signal: float | None = None,
        target_nbins: int | None = None,
        mask: MaskLike = None,
        min_signal: float | None = None,
        method: str = "mean",
        regul: bool = True,
        maxiter: int = 50,
        verbose: int = 0,
    ) -> AdaptiveMap:
        """Bin this image adaptively by *signal*, keeping its geometry.

        Pixels are merged into regions of comparable signal — a Voronoi-like
        tessellation — and every binned pixel is painted with its region's value: a
        noisy map comes out clean where there is signal, and stays empty where there
        is none.

        Parameters
        ----------
        signal : ImageData or array_like
            Signal strength driving the bin size, e.g. the ``mass.sum`` map that goes
            with this ``vz.mean`` map.  A binned array is oriented for you.
        noise : ImageData or array_like, optional
            Per-pixel noise, which turns the capacity into ``(signal / noise)**2`` —
            the usual ``(S/N)**2``.
        target_capacity : float, optional
            Capacity every bin should reach, in capacity units.  Give exactly one of
            the three targets.
        target_signal : float, optional
            Total signal every bin should reach.  Without *noise* that is the same
            thing as *target_capacity*; with a noise map the capacity is
            ``(S/N)**2`` and the two differ, so pass a capacity instead.
        target_nbins : int, optional
            Number of bins to aim for; the capacity then follows from the total
            signal.
        mask : array_like of bool, optional
            Pixels that may be binned; the rest stay unbinned and transparent.
        min_signal : float, optional
            Drop pixels fainter than this — the "only show the high-signal region"
            switch.
        method : {"mean", "median", "sum", "weighted"}, default: "mean"
            How the pixels of a region are reduced to its value; ``"weighted"``
            weights pixels by their capacity.
        regul : bool, default: True
            Let PowerBin regularise the bin shapes; off means accretion only.
        maxiter : int, default: 50
            Maximum number of regularisation iterations.
        verbose : int, default: 0
            PowerBin verbosity; the default keeps the library quiet.

        Returns
        -------
        AdaptiveMap
            The partition, and the painted map as ``.image``.

        Examples
        --------
        >>> velocity = ImageData.from_bins(bins2d, "vz.mean")  # doctest: +SKIP
        >>> mass = ImageData.from_bins(bins2d, "mass.sum")  # doctest: +SKIP
        >>> binned = velocity.process.adaptive.bin(mass, target_nbins=200)  # doctest: +SKIP
        >>> binned.display.draw(cmap="sauron", symmetric=True, colorbar=True)  # doctest: +SKIP
        >>> binned.n_bins  # doctest: +SKIP
        196

        See Also
        --------
        :func:`~pynbodyext.imaging.image.adaptive.adaptive_bin_map` :
            The array-level form, with the binning details.
        :class:`~pynbodyext.imaging.image.adaptive.AdaptiveMap` :
            What comes back: the regions, their statistics and the painted map.
        """
        return adaptive_bin_map(
            self.image,
            aligned_values(signal),
            noise=None if noise is None else aligned_values(noise),
            target_capacity=target_capacity,
            target_signal=target_signal,
            target_nbins=target_nbins,
            mask=aligned_mask(mask),
            min_signal=min_signal,
            method=method,
            x_edges=self.x_edges,
            y_edges=self.y_edges,
            x_units=self.x_units,
            y_units=self.y_units,
            x_label=self.x_label,
            y_label=self.y_label,
            regul=regul,
            maxiter=maxiter,
            verbose=verbose,
            label=self.label,
            units=self.units,
        )
