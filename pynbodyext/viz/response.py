"""Evaluate transfer curves at specified physical values independently of a camera."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.imaging.volume.transfer import TransferFunction, _Layer
from pynbodyext.util.arrays import array_unit_source, scalar_in_units


@dataclass(frozen=True, eq=False)
class TransferProfile:
    """Per-kpc source and grey extinction, plus the response of one homogeneous slab.

    Attributes
    ----------
    field : str
        Named transfer input varied along the scan.
    values : SimArray
        Increasing physical coordinates of the transfer scan.
    length_kpc : float
        Slab thickness in physical kpc.
    emission : ndarray
        Linear RGB emissivity per kpc with shape (N, 3).
    opacity : ndarray
        Grey optical depth per kpc for each coordinate.
    layers : tuple[ndarray, ...]
        Per-layer coefficients in scan order before colouring.
    rgb : ndarray
        Emergent slab RGB intensities in (N, 3) order.
    transmittance : ndarray
        Fraction of incident light transmitted through the slab.
    stellar_transmittance : ndarray
        RGB transmission of stellar light through the slab.
    histogram : ndarray | None
        Optional counts or total sample weights in each bin.
    edges : SimArray | None
        Bin boundaries in field units when samples were supplied.
    weight_label : str
        Label indicating counts or weights for plotting.
    log : bool
        Use positive scan coordinates and logarithmic bins and axes.

    See Also
    --------
    transfer_profile : Scan the response at fixed physical conditions.

    Notes
    -----
    Histogram entries are sums of sample weights or counts in field units.
    Each row of layers contains the coefficient of one gas layer before color.
    Stellar dust is reported separately through stellar_transmittance.

    Transmission for a homogeneous slab of length L and opacity k is exp(-k L). The
    profile isolates one transfer function from line-of-sight mixing.

    Examples
    --------
    Scan a red emitter with no absorption.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> tf = viz.TransferFunction().constant(color="red", weight_field="rho", reference=1)
    >>> p = viz.transfer_profile(tf, "rho", [1.0, 2.0])
    >>> assert np.allclose(p.transmittance, 1) and p.rgb.shape == (2, 3)
    """

    field: str
    values: SimArray
    length_kpc: float
    emission: np.ndarray
    opacity: np.ndarray
    layers: tuple[np.ndarray, ...]
    rgb: np.ndarray
    transmittance: np.ndarray
    stellar_transmittance: np.ndarray
    histogram: np.ndarray | None
    edges: SimArray | None
    weight_label: str
    log: bool

    def draw(self, axes: Any = None) -> tuple[Any, ...]:
        """Draw emission, slab transmission and any supplied distribution.

        Return the axes.
        """
        n = 2 if self.histogram is None else 3
        if axes is None:
            from matplotlib import pyplot as plt

            _, axes = plt.subplots(n, 1, sharex=True, figsize=(7, 2 * n), layout="constrained")
        plots = tuple(axes)
        if len(plots) != n:
            raise ValueError(f"Supply {n} axes.")
        top, middle = plots[:2]
        for i, color in enumerate(("tab:red", "tab:green", "tab:blue")):
            top.plot(self.values, self.emission[:, i], color=color, label="RGB"[i])
            if not np.array_equal(self.stellar_transmittance[:, i], self.transmittance):
                middle.plot(
                    self.values, self.stellar_transmittance[:, i], color=color, ls="--", label=f"Stars {'RGB'[i]}"
                )
        top.set_ylabel("Emission / kpc")
        top.legend(ncols=3)
        middle.plot(self.values, self.transmittance, label=f"Gas, {self.length_kpc:g} kpc", color="0.45")
        middle.set(ylabel="Transmission", ylim=(-0.03, 1.03))
        middle.legend()
        if self.histogram is not None:
            plots[-1].stairs(self.histogram, self.edges, fill=True, alpha=0.5)
            plots[-1].set_ylabel(self.weight_label)
        if self.log:
            for ax in plots:
                ax.set_xscale("log")
        plots[-1].set_xlabel(f"{self.field} [{self.values.units}]")
        return plots


def _values(x: Any) -> SimArray:
    source = array_unit_source(x)
    raw = np.asarray(x)
    if raw.dtype.kind not in "iuf":
        raise ValueError("Supply real numerical values.")
    return SimArray(
        np.where(np.ma.getmaskarray(x), np.nan, raw.astype(float)), source.units if units.has_unit(source) else "1"
    )


def _histogram(
    x: SimArray, samples: Any, weights: Any, bins: int, log: bool
) -> tuple[np.ndarray | None, SimArray | None, str]:
    raw = np.asarray(x)
    histogram = edges = None
    label = "Count"
    if samples is not None:
        if isinstance(bins, (bool, np.timedelta64)) or not isinstance(bins, (int, np.integer)) or bins < 1:
            raise ValueError("Specify a positive integer number of histogram bins.")
        arr = _values(samples)
        val = np.asarray(
            arr.in_units(x.units)
            if units.has_unit(samples) or (np.ma.isMaskedArray(samples) and units.has_unit(samples.data))
            else arr
        )
        keep = np.isfinite(val) & (val >= raw[0]) & (val <= raw[-1])
        w = None
        if weights is not None:
            weight = _values(weights)
            w = np.asarray(weight)
            if w.shape != val.shape or np.any(w < 0):
                raise ValueError("Provide matching nonnegative sample weights.")
            keep &= np.isfinite(w)
            w = w[keep]
            label = f"Weight [{weight.units}]"
        space = np.geomspace if log else np.linspace
        limits = space(raw[0], raw[-1], int(bins) + 1)
        # Explicit-edge histograms based on differences of cumulative weights
        # lose entire bins after a much larger contribution in another bin.
        indices = np.searchsorted(limits, val[keep], side="right") - 1
        indices = np.minimum(indices, int(bins) - 1)
        histogram = np.bincount(indices, weights=w, minlength=int(bins))
        if not np.isfinite(histogram).all():
            raise ValueError("Sample weights overflowed a histogram bin.")
        edges = SimArray(limits, x.units)
    elif weights is not None:
        raise ValueError("Provide samples with histogram weights.")
    return histogram, edges, label


def transfer_profile(
    transfer: TransferFunction,
    field: str,
    values: Any,
    *,
    fixed: Mapping[str, Any] | None = None,
    length: Any = 1.0,
    samples: Any = None,
    weights: Any = None,
    bins: int = 64,
    log: bool = False,
) -> TransferProfile:
    """Scan one field, holding all other inputs at explicit scalar values.

    Parameters
    ----------
    transfer : TransferFunction
        Gas emission and absorption prescription to evaluate.
    field : str
        Named transfer input varied along the scan.
    values : array_like
        At least two finite increasing sample coordinates in field units.
    fixed : Mapping[str, Any] | None, optional
        Finite scalar for every other field used by the transfer.
    length : quantity, default 1.0
        Positive physical slab thickness, bare in kpc.
    samples : array_like, optional
        Optional distribution to histogram in the scan coordinate units.
    weights : array_like, optional
        Nonnegative sample weights, one per histogram sample.
    bins : int, default 64
        Positive number of histogram intervals.
    log : bool, default False
        Use positive scan coordinates and logarithmic bins and axes.

    Returns
    -------
    TransferProfile
        Linear RGB response and transmission per scan point, with an optional
        weighted histogram.

    See Also
    --------
    TransferProfile : Inspect homogeneous slab intensities and transmission.

    Notes
    -----
    Supply strictly increasing finite coordinates with the same units as the renderer input.
    Bare samples share those units. Use log=True for logarithmic histogram edges and axes.
    The histogram excludes masked or nonfinite samples and samples outside the scan range.

    The histogram summarizes supplied samples independently of the slab response.
    For a non-absorbing gas the emitted intensity grows linearly with slab length.

    Examples
    --------
    Double the relative density at fixed depth and inspect the red channel.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> tf = viz.TransferFunction().constant(color="red", weight_field="rho", reference=1)
    >>> p = viz.transfer_profile(tf, "rho", [1.0, 2.0], length="500 pc")
    >>> assert p.rgb[0, 0] > 0 and np.isclose(p.rgb[1, 0], 2 * p.rgb[0, 0])
    """
    fixed = {} if fixed is None else fixed
    if field not in transfer.fields or set(fixed) != set(transfer.fields) - {field}:
        raise ValueError("Choose a transfer field and fix every other field exactly once.")
    depth = scalar_in_units(length, "kpc", "length")
    if depth <= 0 or np.ma.is_masked(length):
        raise ValueError("Supply a positive unmasked length.")
    x = _values(values)
    raw = np.asarray(x)
    if raw.ndim != 1 or len(raw) < 2 or not np.isfinite(raw).all() or not np.all(np.diff(raw) > 0):
        raise ValueError("Supply at least two strictly increasing finite field values.")
    if not isinstance(log, bool) or (log and raw[0] <= 0):
        raise ValueError("Logarithmic axes require positive coordinates.")
    fields = {field: x}
    for name, number in fixed.items():
        scalar = _values(number)
        if scalar.ndim or not np.isfinite(float(scalar)):
            raise ValueError(f"Supply a finite scalar for {name!r}.")
        fields[name] = SimArray(np.full(len(x), float(scalar)), scalar.units)
    ds = np.full(len(x), depth)
    emission, opacity, _ = transfer._coefficients(fields, ds)
    layers = tuple(
        layer.resolve(fields).evaluate(np.ones(len(x), dtype=bool), layer.weight)
        for layer in transfer._layers
        if isinstance(layer, _Layer)
    )
    rgb, trans, _ = transfer.compose(fields, ds, np.arange(len(x) + 1))
    stellar = transfer._stellar_opacity(fields, opacity)
    stellar_t = np.exp(-stellar * depth) if stellar.ndim == 2 else np.repeat(trans[:, None], 3, axis=1)

    histogram, edges, label = _histogram(x, samples, weights, bins, log)
    return TransferProfile(
        field, x, depth, emission, opacity, layers, rgb, trans, stellar_t, histogram, edges, label, log
    )
