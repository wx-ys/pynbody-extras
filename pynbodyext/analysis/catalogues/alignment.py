"""Object and time alignment of scalar, array and radial measurements."""

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise
from typing import Any, Literal

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.histories.windows import _matches
from pynbodyext.calculate.study.table import SavedResultRef, StudyTable
from pynbodyext.kernels.catalogue import (
    column_unit,
    column_values,
    is_missing,
    percentile_levels,
    quantity_value,
    with_unit,
)
from pynbodyext.util._integers import as_integer

from .population import _aligned_profiles, _profile_percentiles, _profiles

__all__ = ["AlignedResults", "ResultStack", "align_results", "stack_results"]


@dataclass(frozen=True, slots=True, eq=False)
class AlignedResults:
    """Measurements ordered by object, target coordinate and remaining dimensions.

    Attributes
    ----------
    objects : tuple
        Distinct object identities along the leading axis.
    coordinates : ndarray
        Common target grid.
    actual : ndarray
        Candidate coordinate for each object and target, NaN without a candidate.
    indices : ndarray
        Matched input row per cell or −1 if unmatched.
    values : ndarray
        Matched quantities in common units, NaN at missing samples.
    reasons : tuple
        Status per object and target, None for accepted measurements.
    refs : tuple
        Original saved reference or None per input row.
    radial_edges : ndarray or None
        Common boundaries when aligning radial data.
    temperature_cuts : SimArray or None
        Phase boundaries for temperature-resolved inputs.

    See Also
    --------
    align_results : Match measurements to target coordinates.
    stack_results : Count finite contributions and summarize them.

    Notes
    -----
    Matching preserves observed coordinates. Inspect actual before attributing a measurement to
    a requested epoch.

    indices points to the original input row and its entry in refs. A missing
    measurement still has a row index. Rejected or absent matches use -1.
    actual gives the candidate coordinate, even for rejected matches.

    Examples
    --------
    >>> from pynbodyext.properties import align_results
    >>> aligned = align_results([2.0, 4.0], objects=["a", "b"], coordinates=[1, 2])
    >>> assert aligned.indices.tolist() == [[0, -1], [-1, 1]]
    """

    objects: tuple[Hashable, ...]
    coordinates: np.ndarray
    actual: np.ndarray
    indices: np.ndarray
    values: np.ndarray
    reasons: tuple[tuple[str | None, ...], ...]
    refs: tuple[SavedResultRef | None, ...]
    radial_edges: np.ndarray | None
    temperature_cuts: SimArray | None


@dataclass(frozen=True, slots=True, eq=False)
class ResultStack:
    """Equal-object statistics with leading group and coordinate axes.

    Attributes
    ----------
    groups : tuple
        Labels of the population subsets.
    population : ndarray
        Number of distinct objects per subset.
    counts : ndarray
        Contributing objects by subset, coordinate and trailing field indices.
    coverage : ndarray
        Counts divided by subset population for each cell.
    mean : ndarray
        Equal-object average in measurement units.
    levels : tuple of float
        Requested percentile levels.
    percentiles : ndarray
        Percentiles in measurement units, indexed first by level then like mean.
    stderr : ndarray or None
        Estimated standard errors of the mean when resampling was requested.

    See Also
    --------
    stack_results : Choose groups and optional jackknife or bootstrap errors.

    Notes
    -----
    A small scatter among observed values can coincide with low coverage. Only the finite rows
    enter the mean.

    Percentiles insert a leading percentile dimension. Counts include finite
    values only. Population counts distinct objects, including missing rows.

    Examples
    --------
    >>> from pynbodyext.properties import align_results, stack_results
    >>> aligned = align_results([2.0, 4.0], objects=["a", "b"], coordinates=[1, 2])
    >>> group = stack_results(aligned)
    >>> assert group.coverage.tolist() == [[0.5, 0.5]]
    """

    groups: tuple[Hashable, ...]
    population: np.ndarray
    counts: np.ndarray
    coverage: np.ndarray
    mean: np.ndarray
    levels: tuple[float, ...]
    percentiles: np.ndarray
    stderr: np.ndarray | None


def _labels(labels: Iterable[Hashable], n: int) -> dict[Hashable, list[int]]:
    mapping: dict[Hashable, list[int]] = {}
    items = tuple(labels)
    if len(items) != n or not items:
        raise ValueError("Provide one label per row in a nonempty sample.")
    for i, key in enumerate(items):
        if not isinstance(key, Hashable) or is_missing(key):
            raise ValueError("Labels must be nonmissing and hashable.")
        mapping.setdefault(key, []).append(i)
    return mapping


def _samples(rows: list[Any], field: str | None) -> tuple[np.ndarray, list[int]]:
    indices = []
    data: list[np.ndarray] = []
    unit = None
    for i, row in enumerate(rows):
        if row is None:
            continue
        value = row if field is None else row[field]
        if value is None:
            continue
        if not data:
            unit = column_unit(value)
        if (unit is None) != (column_unit(value) is None):
            raise ValueError("All measurements must agree on whether they have units.")
        item = column_values(value, "measurement", unit, vector=False)
        if data and item.shape != data[0].shape:
            raise ValueError("Measurement shapes must match.")
        indices.append(i)
        data.append(item)
    if not data:
        raise ValueError("Need at least one measurement to establish shape and units.")
    return with_unit(np.stack(data), unit), indices


def _decimal(value: float) -> Decimal:
    # Unit conversions can differ by a few binary ULPs, e.g. Myr to Gyr.
    return Decimal(format(value, ".15g"))


def _coordinates(
    n: int, coordinates: Any, targets: Any, tolerance: Any
) -> tuple[np.ndarray, np.ndarray, tuple[Decimal, ...], Decimal | None]:
    unit = column_unit(coordinates)
    source = np.zeros(n) if coordinates is None else column_values(coordinates, "coordinates")
    if len(source) != n or not np.isfinite(source).all():
        raise ValueError("Provide one finite coordinate per row.")
    if unit is None and column_unit(targets) is not None:
        raise ValueError("Dimensional targets need coordinate units.")
    if targets is None:
        # Match and deduplicate at the same precision, preserving the first
        # representative of a coordinate without rounding the result axis.
        union: dict[Decimal, float] = {}
        for value in source:
            union.setdefault(_decimal(value), value)
        grid = np.asarray([union[key] for key in sorted(union)])
    else:
        grid = column_values(targets, "targets", unit)
    requested = tuple(_decimal(v) for v in grid)
    if not grid.size or not np.isfinite(grid).all() or any(a >= b for a, b in pairwise(requested)):
        raise ValueError("Targets must be finite, nonempty and strictly increasing.")
    limit = None if tolerance is None else _decimal(quantity_value(tolerance, unit, "tolerance"))
    if limit is not None and limit < 0:
        raise ValueError("tolerance must be nonnegative.")
    if targets is None:
        limit = Decimal(0)
    return source, with_unit(grid.copy(), unit), requested, limit


def align_results(
    results: StudyTable | Iterable[Any],
    *,
    label: str | None = None,
    field: str | None = None,
    objects: Iterable[Hashable] | None = None,
    coordinates: Any = None,
    targets: Any = None,
    tolerance: Any = None,
    prefer: Literal["nearest", "earlier", "later"] = "nearest",
    radial: bool = False,
    scales_kpc: Any = None,
    coarsen_to: Any = None,
    weight_field: str | None = None,
) -> AlignedResults:
    """Align one row per observation on a common coordinate axis.

    Parameters
    ----------
    results : iterable or StudyTable
        One observation per row, with None for a missing measurement.
    label : str, optional
        Study column name for table inputs.
    field : str, optional
        Field to extract from each structured measurement.
    objects : iterable, optional
        Stable object key per row for repeated observations.
    coordinates : array-like, optional
        Observation coordinates in one common unit.
    targets : array-like, optional
        Output coordinate grid, default exact union.
    tolerance : scalar, optional
        Maximum allowed separation in coordinate units.
    prefer : {'nearest', 'earlier', 'later'}
        Selection direction, default nearest.
    radial : bool
        Enable radial grid checks and optional rebinning. Default False.
    scales_kpc : array-like, optional
        Positive scale per observation for dimensionless radial coordinates.
    coarsen_to : array-like, optional
        Subset of common edges defining larger whole bins.
    weight_field : str, optional
        Weight totals for merging means. Omit to merge additive values.

    Returns
    -------
    AlignedResults
        Object by target arrays carrying values, source indices, actual coordinates, reasons and
        input receipts. Remaining field dimensions follow these axes.

    See Also
    --------
    stack_results : Reduce aligned rows by object group.

    Notes
    -----
    Nearest matching minimizes absolute coordinate difference within each object's observed
    range. Retain reasons alongside values to distinguish rejected candidates from missing data.

    Input may be arrays, dictionaries, or a saved StudyTable with label.
    Provide a stable object identifier per row when stacking repeated
    observations. Coordinates may be time, redshift or event-relative time.
    Without targets, use the exact union. Explicit targets allow nearest
    matches inside each object's range, optionally with a tolerance. Match
    before testing coverage. Do not interpolate or reuse an output twice.

    For physical radial measurements pass radial=True and a field. Radius
    normalization, whole-bin merging and phase checks follow stack_profiles.
    Other arrays must already use corresponding axes. Missing rows are None.

    Examples
    --------
    >>> from pynbodyext.properties import align_results, stack_results
    >>> aligned = align_results([2.0, 4.0], objects=["a", "b"], coordinates=[1, 1])
    >>> assert aligned.indices.tolist() == [[0], [1]]
    >>> assert stack_results(aligned).mean[0, 0] == 3
    """
    rows, refs = _profiles(results, label)
    if isinstance(results, np.ndarray) and column_unit(results) is not None:
        # Iterating a scalar StudyTable column drops its unit and mask.
        rows = [SimArray(x, column_unit(results)) for x in column_values(results, "measurement", vector=False)]
    n = len(rows)
    if objects is None:
        objects = results.objects if isinstance(results, StudyTable) else range(n)
    grouped = _labels(objects, n)
    if prefer not in ("nearest", "earlier", "later"):
        raise ValueError("Invalid preference for coordinate matching.")
    source, grid, requested, limit = _coordinates(n, coordinates, targets, tolerance)
    edges = cuts = None
    if radial:
        if not field:
            raise ValueError("Specify a radial measurement field.")
        if isinstance(scales_kpc, str) and isinstance(results, StudyTable):
            scales_kpc = results.column(scales_kpc)
        edges, cuts, samples, available = _aligned_profiles(rows, field, scales_kpc, coarsen_to, weight_field)
    else:
        if any(value is not None for value in (scales_kpc, coarsen_to, weight_field)):
            raise ValueError("Radial normalization and merging require radial=True.")
        samples, available = _samples(rows, field)
    lookup = dict(zip(available, np.asarray(samples), strict=True))
    shape = (len(grouped), len(grid))
    actual = np.full(shape, np.nan)
    indices = np.full(shape, -1, dtype=np.intp)
    values = np.full((*shape, *samples.shape[1:]), np.nan)
    failures = []
    for i, group in enumerate(grouped.values()):
        order = sorted(group, key=lambda idx: source[idx])
        axis = [_decimal(source[j]) for j in order]
        if len(set(axis)) != len(order):
            raise ValueError("An object cannot have duplicate coordinates.")
        selected, reasons = _matches(axis, Decimal(0), requested, prefer, limit)
        for j, index in enumerate(selected):
            if index is None:
                continue
            row = order[index]
            actual[i, j] = source[row]
            if reasons[j] is not None:
                continue
            indices[i, j] = row
            if row not in lookup:
                reasons[j] = "missing"
                if isinstance(results, StudyTable) and label is not None:
                    cell = results.cell(results.objects[row], label)
                    if not cell.has_value:
                        reasons[j] = cell.reason or cell.status
                continue
            values[i, j] = lookup[row]
        failures.append(tuple(reasons))
    values[~np.isfinite(values)] = np.nan
    return AlignedResults(
        tuple(grouped),
        grid,
        with_unit(actual, column_unit(grid)),
        indices,
        with_unit(values, column_unit(samples)),
        tuple(failures),
        refs,
        edges,
        cuts,
    )


def _average(data: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return np.divide(np.nansum(data, axis=0), counts, out=np.full(counts.shape, np.nan), where=counts > 0)


def _errors(
    data: np.ndarray, counts: np.ndarray, mean: np.ndarray, draws: int, rng: np.random.Generator | None
) -> np.ndarray:
    if rng is None:
        # Delete-one jackknife for a mean equals the sample SD / sqrt(n).
        squared = np.nansum((data - mean) ** 2, axis=0)
        return np.sqrt(np.divide(squared, counts * (counts - 1), out=np.full(mean.shape, np.nan), where=counts > 1))
    # Stream whole-object bootstrap draws. Invalid pixels may vary by draw.
    center = np.zeros_like(mean)
    m2 = np.zeros_like(mean)
    valid = np.zeros_like(counts)
    for _ in range(draws):
        sample = data[rng.integers(0, len(data), size=len(data))]
        estimate = _average(sample, np.isfinite(sample).sum(axis=0))
        seen = np.isfinite(estimate)
        valid[seen] += 1
        delta = estimate[seen] - center[seen]
        center[seen] += delta / valid[seen]
        m2[seen] += delta * (estimate[seen] - center[seen])
    return np.sqrt(np.divide(m2, valid - 1, out=np.full(mean.shape, np.nan), where=(valid > 1) & (counts > 1)))


def stack_results(
    aligned: AlignedResults,
    *,
    groups: Iterable[Hashable] | None = None,
    percentiles: Iterable[float] = (16, 50, 84),
    errors: Literal["jackknife", "bootstrap"] | None = None,
    draws: int = 1000,
    seed: int = 0,
) -> ResultStack:
    """Summarize aligned measurements by a group label per distinct object.

    Parameters
    ----------
    aligned : AlignedResults
        Measurements on a shared object and coordinate grid.
    groups : iterable, optional
        Group label per distinct object, default one group.
    percentiles : iterable of float
        Output levels in percent, default 16, 50 and 84.
    errors : {'jackknife', 'bootstrap'}, optional
        Uncertainty method for each mean.
    draws : int
        Bootstrap replicates, default 1000.
    seed : int
        Bootstrap random seed, default zero.

    Returns
    -------
    ResultStack
        Counts, coverage and mean in group and coordinate order, percentiles with a leading level
        dimension and optional standard errors.

    See Also
    --------
    align_results : Prepare the common coordinates and coverage mask.

    Notes
    -----
    Coverage is the fraction of objects in the group contributing finite data to a given cell.
    Values are weighted equally within that subset.

    Group keys may be tuples such as (simulation, mass_bin). Resampling
    estimates the uncertainty of the mean. Bootstrap draws preserve each
    object's complete history. The analytic delete-one jackknife and both
    error estimates require at least two valid objects per reported cell.

    Examples
    --------
    >>> from pynbodyext.properties import align_results, stack_results
    >>> aligned = align_results([2.0, 4.0], objects=["a", "b"], coordinates=[0, 0])
    >>> group = stack_results(aligned, errors="jackknife")
    >>> assert group.mean[0, 0] == 3 and group.stderr[0, 0] == 1
    """
    if errors not in (None, "bootstrap", "jackknife"):
        raise ValueError("errors must be bootstrap, jackknife or None.")
    rng = None
    if errors == "bootstrap":
        draws = as_integer(draws, "draws", 2)
        rng = np.random.default_rng(as_integer(seed, "seed", 0))
    levels = percentile_levels(percentiles)
    n = len(aligned.objects)
    grouped = _labels(["all"] * n if groups is None else groups, n)
    populations = np.array([len(index) for index in grouped.values()])
    arrays, means, counts, estimates = [], [], [], []
    for indices in grouped.values():
        data = np.asarray(aligned.values)[indices]
        exponent = np.frexp(np.max(np.abs(data), axis=0, where=np.isfinite(data), initial=0.0))[1]
        scaled = np.ldexp(data, -exponent)
        p, count = _profile_percentiles(data, levels)
        mean = _average(scaled, count)
        arrays.append(p)
        means.append(np.ldexp(mean, exponent))
        counts.append(count)
        if errors is not None:
            estimates.append(np.ldexp(_errors(scaled, count, mean, draws, rng), exponent))
    total = np.stack(counts)
    coverage = total / populations.reshape((-1,) + (1,) * (total.ndim - 1))
    unit = column_unit(aligned.values)
    return ResultStack(
        tuple(grouped),
        populations,
        total,
        coverage,
        with_unit(np.stack(means), unit),
        levels,
        with_unit(np.stack(arrays, axis=1), unit),
        with_unit(np.stack(estimates), unit) if estimates else None,
    )
