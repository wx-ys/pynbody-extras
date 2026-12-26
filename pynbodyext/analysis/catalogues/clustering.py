"""Periodic pair statistics for a complete cubic volume."""

import math
from collections.abc import Hashable, Iterable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from itertools import chain
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody.array import SimArray
from scipy.spatial import cKDTree

from pynbodyext.kernels.catalogue import _array, _check_dimension, _column_number, _identities, _unit
from pynbodyext.kernels.catalogue_groups import _axis
from pynbodyext.kernels.intervals import SampleAxis
from pynbodyext.util._integers import as_integer

__all__ = ["NeighbourRedFraction", "PeriodicCorrelation", "neighbour_red_fraction", "periodic_correlation"]

_PAIR_BUDGET = 8_192


@dataclass(frozen=True, slots=True, eq=False)
class PeriodicCorrelation:
    """Shell counts, weighted counts, full-catalogue normalization and correlation.

    Attributes
    ----------
    edges : ndarray
        Shell boundaries in position units.
    count : ndarray
        Raw pair counts in the shells.
    pair_weight : ndarray
        Sum of pair weights in each shell.
    total_weight : float
        Pair weight of the whole eligible catalogue before binning.
    expected : ndarray
        Uniform expectation for each shell in the periodic volume.
    xi : ndarray
        Dimensionless correlation per shell, NaN for zero expected weight.

    See Also
    --------
    periodic_correlation : Count pairs under periodic boundary conditions.

    Notes
    -----
    The estimator is pair_weight / expected − 1. A shell with no pairs and positive expectation
    has correlation −1.

    Examples
    --------
    >>> from pynbodyext.properties import periodic_correlation
    >>> result = periodic_correlation([[0, 0, 0], [2, 0, 0]], [0, 1, 2], boxsize=10)
    >>> assert result.xi[0] == -1 and result.count[1] == 1
    """

    edges: np.ndarray
    count: np.ndarray
    pair_weight: np.ndarray
    total_weight: float
    expected: np.ndarray
    xi: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class NeighbourRedFraction:
    """Secondary red fraction with optional leave-one-subcube-out estimates.

    Attributes
    ----------
    edges : ndarray
        Separation boundaries in position units.
    pair_weight : ndarray
        Sum of directed primary-secondary weights per shell.
    red_weight : ndarray
        Weight of pairs with a red secondary per shell.
    fraction : ndarray
        Red weight divided by all pair weight, NaN when the denominator vanishes.
    jackknife : ndarray or None
        Leave-one-subcube-out fractions by subcube and shell, if requested.
    error : ndarray or None
        Jackknife error per shell when resampling is enabled.

    See Also
    --------
    neighbour_red_fraction : Select primaries and count red companions.

    Notes
    -----
    A given secondary contributes once for each eligible primary. A crowded region can therefore
    contribute more pairs than its object count.

    Examples
    --------
    >>> from pynbodyext.properties import neighbour_red_fraction
    >>> f = neighbour_red_fraction([[0, 0, 0], [1, 0, 0]], [True, False], [0, 2], boxsize=10)
    >>> assert f.red_weight[0] == 1 and f.pair_weight[0] == 2
    """

    edges: np.ndarray
    pair_weight: np.ndarray
    red_weight: np.ndarray
    fraction: np.ndarray
    jackknife: np.ndarray | None
    error: np.ndarray | None


def _weights(values: ArrayLike | None, size: int) -> np.ndarray:
    if values is None:
        return np.broadcast_to(1.0, size)
    w = _array(values, "weights", "1")
    if len(w) != size or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("Provide one finite nonnegative weight per position.")
    return w


def _lengths(values: ArrayLike, primary: ArrayLike, name: str) -> np.ndarray:
    """Use the primary snapshot's cosmological context for the whole cube."""
    unit = _unit(values)
    scale = 1.0 if unit is None else _column_number(unit, primary, name)
    raw = _array(values, name, vector=False)
    return raw if scale == 1 else raw * scale


def _coordinates(values: ArrayLike, length: float, primary: ArrayLike) -> np.ndarray:
    _check_dimension(values, "kpc", "position")
    pos = _lengths(values, primary, "positions")
    if pos.ndim != 2 or pos.shape[1] != 3 or not np.isfinite(pos).all():
        raise ValueError("Expected finite (N, 3) positions.")
    if not pos.size or (pos.min() >= 0 and pos.max() < length):
        return pos
    # A negative value just below zero can wrap to exactly the box length.
    wrapped = np.remainder(pos, length)
    wrapped[wrapped == length] = 0.0
    return wrapped


def _wide(values: np.ndarray) -> np.ndarray:
    return np.frompyfunc(Decimal.from_float, 1, 1)(values)


@dataclass(slots=True)
class _Pairs:
    primary: np.ndarray
    secondary: np.ndarray
    w: np.ndarray
    v: np.ndarray
    excluded: np.ndarray
    auto: bool
    box: float
    edges: np.ndarray
    axis: SampleAxis

    def __post_init__(self) -> None:
        # A global scale can erase an isolated pair if a much larger object
        # lies outside its shell. Reserve wide exponents for extreme inputs.
        if any(np.any(np.abs(np.frexp(w)[1]) > 450) for w in (self.w, self.v)):
            self.w = _wide(self.w)
            self.v = _wide(self.v)

    def total(self) -> float | Decimal:
        # Sum the two sides of each excluded index separately. Subtracting
        # self products from the squared total can cancel the entire signal.
        after = np.cumsum(self.v[::-1])[::-1]
        suffix = np.append(after, 0)
        if self.auto:
            eligible = suffix[1:]
        else:
            prefix = np.insert(np.cumsum(self.v), 0, 0)
            eligible = np.where(self.excluded < 0, suffix[0], prefix[self.excluded] + suffix[self.excluded + 1])
        products = self.w * eligible
        return sum(products, Decimal(0)) if products.dtype == object else math.fsum(products)

    def batches(self, *, directed: bool) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield complete primary rows in tree order, allowing one oversized row."""
        if not len(self.primary) or not len(self.secondary):
            return
        scale = np.ldexp(1.0, np.frexp(self.box)[1] - 1)
        tree = cKDTree(self.secondary if scale == 1 else self.secondary / scale, boxsize=self.box / scale)
        query = tree.data if self.auto else (self.primary if scale == 1 else self.primary / scale)
        limit = np.nextafter(float(self.edges[-1]) / scale, np.inf)
        counts = tree.query_ball_point(query, limit, return_length=True)
        ends = np.cumsum(counts)
        # Bound the number of candidates and the per-primary histogram workspace.
        rows = max(1, _PAIR_BUDGET // self.axis.nbins)
        stop = 0
        while stop < len(query):
            start = stop
            budget = int(ends[start] - counts[start]) + _PAIR_BUDGET
            stop = min(start + rows, max(start + 1, int(np.searchsorted(ends, budget, side="right"))))
            i = np.repeat(np.arange(start, stop), counts[start:stop])
            if not len(i):
                continue
            # The scalar query used tree traversal order, including for coincident points.
            neighbours = tree.query_ball_point(query[start:stop], limit, return_sorted=False)
            j = np.fromiter(chain.from_iterable(neighbours), np.intp, count=len(i))
            del neighbours
            keep = j > i if self.auto and not directed else j != self.excluded[i]
            if not keep.all():
                i, j = i[keep], j[keep]
            if not len(j):
                continue
            delta = self.secondary[j]
            delta -= self.primary[i]
            np.abs(delta, out=delta)
            np.minimum(delta, self.box - delta, out=delta)
            bins, valid = self.axis.assign(np.hypot.reduce(delta, axis=1))
            del delta
            if valid.all():
                yield i, j, bins
            elif valid.any():
                yield i[valid], j[valid], bins[valid]


def _pairs(
    positions: ArrayLike,
    edges: ArrayLike,
    boxsize: Any,
    other: ArrayLike | None,
    ids: Iterable[Hashable] | None,
    other_ids: Iterable[Hashable] | None,
    weights: ArrayLike | None,
    other_weights: ArrayLike | None,
) -> _Pairs:
    box = _column_number(boxsize, positions, "boxsize")
    if box <= 0:
        raise ValueError("Use a positive box length.")
    unit = _unit(positions)
    bounds, axis = _axis(_lengths(edges, positions, "edges"))
    if bounds[0] < 0 or bounds[-1] > box / 2:
        raise ValueError("Use radii between zero and half the box length.")
    if unit is not None:
        bounds = SimArray(bounds, unit, sim=getattr(positions, "sim", None))
    x = _coordinates(positions, box, positions)
    a = _weights(weights, len(x))
    keys = _identities(ids, len(x)) if ids is not None else ()
    if other is None:
        if other_ids is not None or other_weights is not None:
            raise ValueError("Secondary labels and weights require a secondary catalogue.")
        return _Pairs(x, x, a, a, np.arange(len(x)), True, box, bounds, axis)
    if (ids is None) != (other_ids is None):
        raise ValueError("Provide both identity vectors or neither.")
    y = _coordinates(other, box, positions)
    b = _weights(other_weights, len(y))
    excluded = np.full(len(x), -1, dtype=np.intp)
    if other_ids is not None:
        index = {key: i for i, key in enumerate(_identities(other_ids, len(y)))}
        excluded[:] = [index.get(key, -1) for key in keys]
    return _Pairs(x, y, a, b, excluded, False, box, bounds, axis)


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    return np.asarray(result, dtype=float)


def _add_rows(out: np.ndarray, primary: np.ndarray, bins: np.ndarray, products: np.ndarray) -> None:
    """Match one bincount per primary followed by addition in catalogue order."""
    if not len(primary):
        return
    if products.dtype == object:
        np.add.at(out, bins, products)
        return
    n = len(out)
    rows = primary - primary[0]
    hist = np.bincount(rows * n + bins, products, minlength=(rows[-1] + 1) * n).reshape(-1, n)
    hist[0] += out
    np.add.accumulate(hist, axis=0, out=hist)
    out[:] = hist[-1]


def periodic_correlation(
    positions: ArrayLike,
    edges: ArrayLike,
    *,
    boxsize: Any,
    other: ArrayLike | None = None,
    ids: Iterable[Hashable] | None = None,
    other_ids: Iterable[Hashable] | None = None,
    weights: ArrayLike | None = None,
    other_weights: ArrayLike | None = None,
) -> PeriodicCorrelation:
    """Estimate xi = weighted pair count / uniform expectation - 1.

    Parameters
    ----------
    positions : array-like
        Primary coordinates, shape (N, 3).
    edges : array-like
        Increasing separation boundaries in position units.
    boxsize : scalar
        Positive cubic periodic side length.
    other : array-like, optional
        Secondary coordinates for a cross-correlation. Omit for auto pairs.
    ids : iterable, optional
        Unique primary identities for self exclusion.
    other_ids : iterable, optional
        Secondary identities in the same namespace as ids.
    weights : array-like, optional
        Nonnegative primary weights, one per object. Default unit weights.
    other_weights : array-like, optional
        Secondary weights for a cross-correlation, default unit weights.

    Returns
    -------
    PeriodicCorrelation
        Shell counts, pair_weight, expected weight and dimensionless xi, with the total pair weight
        before binning.

    See Also
    --------
    neighbour_red_fraction : Measure a directional colour statistic on the same separations.

    Notes
    -----
    With eligible pair weight W in a cube of side L, a shell from a to b has expectation W 4 pi
    (b^3 - a^3)/(3 L^3). Partial survey geometry breaks this normalization.

    Use only a complete periodic cube. Supply (N, 3) positions, a box length
    and radial edges through half the box length. Bare lengths share the
    primary coordinate units. Include lower bin edges and the final upper
    edge. Empty normalizations yield NaN.

    Autocorrelation counts unordered distinct pairs. With `other`, cross
    pairs are independent unless both unique ID vectors are given, in
    which case equal IDs are excluded. Pair weights are products. The
    expectation uses *all* eligible pairs before the separation cut and
    the spherical shell volume divided by the box volume.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import periodic_correlation
    >>> pairs = periodic_correlation([[0, 0, 0], [9, 0, 0]], [0, 1], boxsize=10)
    >>> assert pairs.count[0] == 1
    >>> assert np.isclose(pairs.xi[0] + 1, 3000 / (4 * np.pi))
    """
    pairs = _pairs(positions, edges, boxsize, other, ids, other_ids, weights, other_weights)
    n = pairs.axis.nbins
    count = np.zeros(n, dtype=np.intp)
    observed = np.zeros(n, dtype=pairs.w.dtype)
    weighted = weights is not None or other_weights is not None
    for i, j, bins in pairs.batches(directed=False):
        count += np.bincount(bins, minlength=n)
        if weighted:
            _add_rows(observed, i, bins, pairs.w[i] * pairs.v[j])
    if not weighted:
        observed[:] = count
    total = pairs.total()
    r = np.asarray(pairs.edges) / pairs.box
    a, b = r[:-1], r[1:]
    volume = (4 * np.pi / 3) * (np.diff(np.asarray(pairs.edges)) / pairs.box) * (a * a + a * b + b * b)
    expected = _wide(volume) * total if isinstance(total, Decimal) else volume * total
    xi = _divide(observed, expected) - 1
    return PeriodicCorrelation(
        pairs.edges, count, np.asarray(observed, dtype=float), float(total), np.asarray(expected, dtype=float), xi
    )


def _regions(pos: np.ndarray, box: float, divisions: int) -> np.ndarray:
    xyz = np.minimum((pos / box * divisions).astype(np.intp), divisions - 1)
    return np.ravel_multi_index(xyz.T, (divisions,) * 3)


def neighbour_red_fraction(
    positions: ArrayLike,
    red: ArrayLike,
    edges: ArrayLike,
    *,
    boxsize: Any,
    other: ArrayLike | None = None,
    ids: Iterable[Hashable] | None = None,
    other_ids: Iterable[Hashable] | None = None,
    weights: ArrayLike | None = None,
    other_weights: ArrayLike | None = None,
    divisions: int | None = None,
) -> NeighbourRedFraction:
    """Measure the weighted red fraction of secondaries in separation bins.

    Parameters
    ----------
    positions : array-like
        Primary positions in a complete periodic cube, shape (N, 3).
    red : array-like of bool
        Red classification of each secondary.
    edges : array-like
        Increasing separation boundaries through half the box size.
    boxsize : scalar
        Periodic side length in coordinate units.
    other : array-like, optional
        Secondary positions. Omit to use the primary sample.
    ids : iterable, optional
        Unique primary IDs.
    other_ids : iterable, optional
        Unique secondary IDs for cross-sample self exclusion.
    weights : array-like, optional
        Primary weights, default ones.
    other_weights : array-like, optional
        Secondary weights for a second catalogue.
    divisions : int, optional
        Number of jackknife cells per dimension.

    Returns
    -------
    NeighbourRedFraction
        Shell red_weight, pair_weight and fraction, plus jackknife replicates and errors when
        requested.

    See Also
    --------
    periodic_correlation : Estimate clustering with the same periodic geometry.

    Notes
    -----
    In each shell divide the sum of directed pair weights with a red secondary by the sum over
    all directed pairs. Repeated companions can contribute to multiple primaries.

    Use the pair conventions of periodic_correlation with directed pairs,
    also for a single sample. Supply one boolean red flag per secondary.
    Each primary-secondary association contributes its product weight.

    For spatial jackknife errors, divide each axis into `divisions` equal
    segments. Each replicate removes both primaries and secondaries in one
    subcube, ordered with z changing fastest. Empty denominators give NaN.
    Errors use (K-1)/K times the sum of squared deviations from the mean
    of K replicates for the variance, requiring all replicates to be valid.

    Examples
    --------
    >>> from pynbodyext.properties import neighbour_red_fraction
    >>> f = neighbour_red_fraction([[0, 0, 0], [1, 0, 0]], [True, False], [0, 2], boxsize=10)
    >>> assert f.fraction[0] == 0.5 and f.pair_weight[0] == 2
    """
    pairs = _pairs(positions, edges, boxsize, other, ids, other_ids, weights, other_weights)
    flags = np.asarray(red)
    if flags.dtype.kind != "b" or flags.shape != pairs.v.shape or np.ma.is_masked(red):
        raise ValueError("Provide one boolean red flag per secondary object.")
    n = pairs.axis.nbins
    groups = 0 if divisions is None else as_integer(divisions, "divisions", 2)
    k = groups**3
    all_weights = np.zeros((k + 1, n), dtype=pairs.w.dtype)
    red_weights = np.zeros_like(all_weights)
    weighted = weights is not None or other_weights is not None
    if groups:
        first = _regions(pairs.primary, pairs.box, groups)
        second = first if pairs.auto else _regions(pairs.secondary, pairs.box, groups)
    for i, j, bins in pairs.batches(directed=True):
        red_mask = flags[j]
        if weighted:
            # Subtracting excluded weights can erase tiny surviving contributions.
            products = pairs.w[i] * pairs.v[j]
            red_products = products * red_mask
            _add_rows(all_weights[-1], i, bins, products)
            _add_rows(red_weights[-1], i, bins, red_products)
            if groups:
                a, b = first[i], second[j]
                for region in range(k):
                    keep = (a != region) & (b != region)
                    ii, bb = i[keep], bins[keep]
                    _add_rows(all_weights[region], ii, bb, products[keep])
                    _add_rows(red_weights[region], ii, bb, red_products[keep])
        else:
            all_weights[-1] += np.bincount(bins, minlength=n)
            red_weights[-1] += np.bincount(bins[red_mask], minlength=n)
            if groups:
                # Each pair is omitted once for each distinct endpoint region.
                a, b = first[i], second[j]
                diff = a != b
                np.subtract.at(all_weights, (a, bins), 1)
                np.subtract.at(all_weights, (b[diff], bins[diff]), 1)
                np.subtract.at(red_weights, (a, bins), red_mask)
                np.subtract.at(red_weights, (b[diff], bins[diff]), red_mask[diff])
    if groups and not weighted:
        all_weights[:-1] += all_weights[-1]
        red_weights[:-1] += red_weights[-1]
    fraction = _divide(red_weights, all_weights)
    draws = fraction[:-1] if k else None
    error = np.std(draws, axis=0) * np.sqrt(k - 1) if draws is not None else None
    return NeighbourRedFraction(
        pairs.edges, np.asarray(all_weights[-1], dtype=float), np.asarray(red_weights[-1], dtype=float),
        fraction[-1], draws, error
    )
