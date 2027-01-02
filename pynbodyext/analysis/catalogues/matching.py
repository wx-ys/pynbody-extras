"""Reproducible control samples from a detached Study or aligned catalogue columns."""

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from pynbodyext.calculate.study.table import StudyTable
from pynbodyext.kernels.catalogue import (
    catalogue_ids,
    column_values,
    cut_in_column,
    is_missing,
    selected_rows,
    values_in_column,
)
from pynbodyext.kernels.catalogue_groups import group_rows, sample_axis
from pynbodyext.util._integers import as_integer

__all__ = ["ControlMatch", "StratifiedSample", "match_controls", "stratified_sample"]


@dataclass(frozen=True, slots=True)
class StratifiedSample:
    """Selected rows with inclusion probabilities, inverse weights and per-stratum counts.

    Attributes
    ----------
    indices : ndarray
        Source row per draw.
    ids : tuple
        Corresponding object identities.
    probability : ndarray
        Inclusion probability for each selected row.
    weights : ndarray
        Reciprocal probability for each selected row.
    population : ndarray
        Eligible population by stratum.
    selected : ndarray
        Number drawn from each stratum.
    seed : int
        Seed of the random generator used to select rows.

    See Also
    --------
    stratified_sample : Draw capped samples without replacement.

    Notes
    -----
    For n selected of N eligible rows, every selected object represents N/n objects from its own
    stratum. Ineligible rows receive no representation.

    Examples
    --------
    >>> from pynbodyext.properties import stratified_sample
    >>> draw = stratified_sample([8, 8.5, 9], [8, 9, 10], per_bin=1)
    >>> assert draw.weights.tolist() == [2.0, 1.0] and draw.probability[0] == 0.5
    """

    indices: np.ndarray
    ids: tuple[Hashable, ...]
    probability: np.ndarray
    weights: np.ndarray
    population: np.ndarray
    selected: np.ndarray
    seed: int


def stratified_sample(
    values: ArrayLike, edges: ArrayLike, *, per_bin: int, seed: int = 0, ids: Iterable[Hashable] | None = None
) -> StratifiedSample:
    """Sample uniformly without replacement up to `per_bin` rows in each stratum.

    Parameters
    ----------
    values : array-like
        Scalar stratification coordinate per row.
    edges : array-like
        Increasing boundaries in the units of values.
    per_bin : int
        Positive upper bound on draws per stratum.
    seed : int, optional
        Random generator seed, default 0.
    ids : iterable, optional
        Row identities, defaulting to the original indices.

    Returns
    -------
    StratifiedSample
        Drawn row indices and identities, probabilities and weights per draw, and population and
        selected counts per bin.

    See Also
    --------
    mass_function : Use the inverse inclusion probabilities as weights.

    Notes
    -----
    For N eligible objects and n selected objects in a stratum the inclusion probability is n/N
    and the corresponding expansion weight is N/n.

    Pass a scalar column, for example log stellar mass. Bare edges share
    its units. Bins include their lower edges, and the last includes its
    upper edge too. Masked, nonfinite and out-of-range rows are ineligible.
    Use `ids=table.objects` to retain the identity of a detached Study.
    The inverse sampling weights sum to the number of eligible objects.

    Examples
    --------
    >>> from pynbodyext.properties import stratified_sample
    >>> draw = stratified_sample([8, 8.5, 9, 10], [8, 9, 10], per_bin=1)
    >>> assert list(draw.population) == [2, 2]
    >>> assert draw.weights.sum() == 4
    """
    x = column_values(values, "values")
    keys = catalogue_ids(ids, len(x))
    cap = as_integer(per_bin, "per_bin")
    seed = as_integer(seed, "seed", 0)
    rng = np.random.default_rng(seed)
    _, axis = sample_axis(values_in_column(edges, values, "edges"))
    group, _ = axis.assign(x)
    population, strata = group_rows(group, axis.nbins)
    selected = np.minimum(population, cap)
    draws = [rows if len(rows) <= cap else rng.choice(rows, cap, replace=False) for rows in strata]
    indices = np.concatenate(draws)
    bins = group[indices]
    probability = selected[bins] / population[bins]
    return StratifiedSample(
        indices, tuple(keys[i] for i in indices), probability, 1 / probability, population, selected, seed
    )


@dataclass(frozen=True, slots=True)
class ControlMatch:
    """Record a control drawn for one target.

    Offsets are control minus target in the original column units.

    Attributes
    ----------
    target : hashable
        Identity of the object to match.
    control : hashable or None
        Chosen control, absent for an unfilled slot.
    rank : int
        One-based draw number for this target.
    distance : float or None
        Euclidean norm of scaled offsets for a successful draw.
    offsets : dict
        Signed differences by column, empty for an unsuccessful draw.
    weight : float
        Reciprocal of the number of successful matches for the target, zero on failure.
    reason : str or None
        Cause of a missing match, otherwise None.

    See Also
    --------
    match_controls : Find controls in a specified coordinate space.

    Notes
    -----
    Use the original offsets to diagnose systematic mismatches. Equal scaled distances can
    correspond to opposite offsets.

    Examples
    --------
    >>> from pynbodyext.properties import match_controls
    >>> (pair,) = match_controls({"x": [5.0, 3.0]}, [0], [1], scales={"x": 2})
    >>> assert pair.offsets["x"] == -2 and pair.distance == 1
    """

    target: Hashable
    control: Hashable | None
    rank: int
    distance: float | None
    offsets: dict[str, float]
    weight: float
    reason: str | None


def _category(column: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    # Preserve exact integer labels even when other rows have missing values.
    values = np.asarray(column, dtype=object)
    if values.ndim != 1:
        raise ValueError("Exact columns must be one-dimensional.")
    valid = np.array([not is_missing(value) for value in values], dtype=bool)
    valid[np.ma.getmask(column)] = False
    return values, valid


def _eligible_controls(columns: Mapping[str, Any], limits: Mapping[str, tuple[Any, Any]], size: int) -> np.ndarray:
    eligible = np.ones(size, dtype=bool)
    for key, (lower, upper) in limits.items():
        col = columns[key]
        x = column_values(col, key)
        low = cut_in_column(lower, col, key) if lower is not None else -np.inf
        high = cut_in_column(upper, col, key) if upper is not None else np.inf
        if low > high:
            raise ValueError(f"Reversed control limits for {key}.")
        eligible &= np.isfinite(x) & (x >= low) & (x <= high)
    return eligible


def _draw(
    rows: np.ndarray,
    values: np.ndarray,
    sources: tuple[np.ndarray, ...],
    target: int,
    scale: np.ndarray,
    bounds: np.ndarray,
    count: int,
    method: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    delta = values[rows] - values[target]
    inside = np.abs(delta) <= bounds
    for j, column in enumerate(sources):
        limit = float(bounds[j])
        if column.dtype.kind in "iu":
            if column.dtype.itemsize == 8:
                # Compare Python integers before casting offsets for the metric.
                exact = column[rows].astype(object) - int(column[target])
                inside[:, j] = np.abs(exact) <= limit
                delta[:, j] = exact
            continue
        if not 0 < limit < np.inf:
            continue
        missed = ~inside[:, j]
        if missed.any():
            # Both endpoints may round outwards. Measure the spacing towards
            # the other endpoint in the stored precision, before promotion.
            a, b = column[rows[missed]], column[target]
            da = np.abs(a - np.nextafter(a, b)).astype(float)
            db = np.abs(b - np.nextafter(b, a)).astype(float)
            error = 0.5 * da + 0.5 * db + np.finfo(float).eps * limit
            excess = np.abs(delta[missed, j]) - limit
            inside[missed, j] = (np.maximum(da, db) <= limit) & (excess <= error)
    within = np.all(inside, axis=1)
    rows, delta = rows[within], delta[within]
    # Repeated hypot avoids losing a small coordinate or overflowing a square.
    distance = np.hypot.reduce(delta / scale, axis=1)
    if not np.isfinite(distance).all():
        raise ValueError("Nonfinite scaled distances. Rescale the input columns.")
    if method == "nearest":
        chosen = np.argsort(distance, kind="stable")[:count]
    else:
        chosen = rng.choice(len(rows), min(count, len(rows)), replace=False)
    return rows[chosen], delta[chosen], distance[chosen]


def _thresholds(
    columns: Mapping[str, Any], scales: Mapping[str, Any], calipers: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    scale = np.empty(len(scales))
    bounds = np.full(len(scales), np.inf)
    for j, (key, width) in enumerate(scales.items()):
        scale[j] = cut_in_column(width, columns[key], key)
        if key in calipers:
            bounds[j] = cut_in_column(calipers[key], columns[key], key)
    if np.any(scale <= 0) or np.any(bounds < 0):
        raise ValueError("Scales must be positive and calipers nonnegative.")
    return scale, bounds


def match_controls(
    data: StudyTable | Mapping[str, ArrayLike],
    targets: ArrayLike,
    controls: ArrayLike,
    *,
    scales: Mapping[str, Any],
    exact: Sequence[str] = (),
    calipers: Mapping[str, Any] | None = None,
    limits: Mapping[str, tuple[Any, Any]] | None = None,
    count: int = 1,
    method: Literal["nearest", "random"] = "nearest",
    seed: int = 0,
    reuse: bool = True,
    ids: Iterable[Hashable] | None = None,
) -> tuple[ControlMatch, ...]:
    """Match targets to controls in a single catalogue of unique objects.

    Parameters
    ----------
    data : mapping or StudyTable
        Aligned columns for a single sample.
    targets : array-like
        Target row indices or boolean mask.
    controls : array-like
        Candidate control indices or boolean mask.
    scales : mapping
        Positive scale per distance coordinate.
    exact : sequence of str, optional
        Categorical columns requiring equal values.
    calipers : mapping, optional
        Maximum absolute offsets per scaled column.
    limits : mapping, optional
        Inclusive lower and upper bounds on controls.
    count : int
        Requested controls per target, default one.
    method : {'nearest', 'random'}
        Rank by distance by default or draw uniformly.
    seed : int
        Random selection seed, default zero.
    reuse : bool
        Allow control sharing across targets by default.
    ids : iterable, optional
        Unique labels for rows of a mapping.

    Returns
    -------
    tuple of ControlMatch
        One row per requested slot with control ID, scaled distance, offsets, weight and missing
        reason.

    See Also
    --------
    stratified_sample : Draw representatives within fixed bins instead of pairing objects.

    Notes
    -----
    The squared distance is the sum over coordinates of ((control - target) / scale)^2. This
    metric assumes diagonal scaling and does not model covariance.

    Select both groups by integer rows or boolean masks. Exact matches
    are required on the categorical columns in `exact`. Apply inclusive
    lower/upper `limits` to controls only (None opens one side), and
    inclusive absolute-difference `calipers` on any scaled dimension.
    Supply thresholds and positive scales in the original column units or
    as compatible quantities. Exclude masked and nonfinite measurements.

    Nearest selection ranks Euclidean distances after dividing coordinate
    differences by `scales`. Ties follow original catalogue order. Random
    selection is uniform among eligible controls. Each target receives up
    to `count` distinct controls, excluding itself. By default other targets
    can reuse these objects. With reuse=False, earlier targets have priority.

    Rows refer to Study objects or, for a mapping, supplied IDs (default
    row numbers). The weights of successful matches sum to one per target.
    Missing targets and unfilled slots carry an explicit reason and zero
    weight. Use the returned pairs separately from a Study of unique rows.

    Examples
    --------
    >>> from pynbodyext.properties import match_controls
    >>> (pair,) = match_controls({"x": [1.0, 3.0, 5.0]}, [0], [1, 2], scales={"x": 2})
    >>> assert pair.control == 1 and pair.distance == 1 and pair.weight == 1
    """
    count = as_integer(count, "count")
    rng = np.random.default_rng(as_integer(seed, "seed", 0))
    if method not in ("nearest", "random") or not isinstance(reuse, bool):
        raise ValueError("Expected method='nearest' or 'random' and boolean reuse.")
    if not scales or isinstance(exact, str) or set(exact).intersection(scales):
        raise ValueError("Provide scales and a separate sequence of exact column names.")
    limits = {} if limits is None else limits
    calipers = {} if calipers is None else calipers
    if not set(calipers).issubset(scales):
        raise ValueError("Calipers must refer to scaled columns.")
    names = dict.fromkeys((*scales, *exact, *limits))
    columns: dict[str, Any] = {k: data.column(k) if isinstance(data, StudyTable) else data[k] for k in names}
    if any(np.ndim(col) != 1 for col in columns.values()) or len({len(col) for col in columns.values()}) != 1:
        raise ValueError("Matching columns must be aligned one-dimensional arrays.")
    size = len(next(iter(columns.values())))
    if isinstance(data, StudyTable):
        if ids is not None:
            raise ValueError("Study tables already supply their own object IDs.")
        ids = data.objects
    keys = catalogue_ids(ids, size)
    target_rows = selected_rows(targets, size, "targets")
    controls_mask = np.zeros(size, dtype=bool)
    controls_mask[selected_rows(controls, size, "controls")] = True
    controls_mask &= _eligible_controls(columns, limits, size)

    values = np.column_stack([column_values(columns[key], key) for key in scales])
    sources = tuple(np.asarray(columns[key]) for key in scales)
    valid = np.isfinite(values).all(axis=1)
    categories = []
    for key in exact:
        labels, present = _category(columns[key])
        valid &= present
        categories.append(labels)
    scale, bounds = _thresholds(columns, scales, calipers)
    matches: list[ControlMatch] = []
    for i in target_rows:
        reason = "missing_target"
        found = 0
        if valid[i]:
            mask = valid & controls_mask
            mask[i] = False
            for labels in categories:
                mask &= labels == labels[i]
            rows, offsets, distances = _draw(
                np.flatnonzero(mask), values, sources, i, scale, bounds, count, method, rng
            )
            if not reuse:
                controls_mask[rows] = False
            found = len(rows)
            reason = "insufficient_controls" if found else "no_control"
            for rank, j in enumerate(rows):
                difference = dict(zip(scales, offsets[rank].tolist(), strict=True))
                matches.append(
                    ControlMatch(keys[i], keys[j], rank + 1, float(distances[rank]), difference, 1 / found, None)
                )
        for rank in range(found, count):
            matches.append(ControlMatch(keys[i], None, rank + 1, None, {}, 0.0, reason))
    return tuple(matches)
