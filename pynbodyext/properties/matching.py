"""Reproducible control samples from a detached Study or aligned catalogue columns."""

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units

from pynbodyext.calculate import BinAxis
from pynbodyext.calculate.study.table import StudyTable
from pynbodyext.util._integers import as_integer

from .events import _number

__all__ = ["ControlMatch", "StratifiedSample", "match_controls", "stratified_sample"]


def _missing(value: Any) -> bool:
    return (
        value is None or value is np.ma.masked or (isinstance(value, (float, np.floating)) and not np.isfinite(value))
    )


def _identities(ids: Iterable[Hashable] | None, size: int) -> tuple[Hashable, ...]:
    # A numpy cast can coerce heterogeneous IDs to strings or round large integers.
    if ids is None:
        return tuple(range(size))
    keys = tuple(ids)
    if len(keys) != size or any(_missing(key) or not isinstance(key, Hashable) for key in keys):
        raise ValueError("Expected one non-missing, hashable ID per row.")
    if len(set(keys)) != size:
        raise ValueError("Catalogue IDs must be unique.")
    return keys


def _rows(selection: ArrayLike | None, size: int, name: str) -> np.ndarray:
    if selection is None:
        return np.arange(size, dtype=np.intp)
    values = np.asarray(selection)
    if values.ndim != 1 or np.ma.is_masked(selection):
        raise ValueError(f"{name} requires unmasked one-dimensional indices or a boolean mask.")
    if values.dtype.kind == "b":
        if len(values) != size:
            raise ValueError(f"{name} mask must match the catalogue length.")
        return np.flatnonzero(values)
    if values.size and (values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values >= size)):
        raise ValueError(f"{name} indices must be integers in the catalogue range.")
    if len(np.unique(values)) != len(values):
        raise ValueError(f"{name} cannot contain duplicate rows.")
    return values.astype(np.intp, copy=False)


def _real_column(column: ArrayLike, name: str) -> np.ndarray:
    values = np.asarray(column)
    if values.ndim != 1 or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real, one-dimensional column.")
    return np.where(np.ma.getmaskarray(column), np.nan, values.astype(float, copy=False))


def _column_number(value: Any, column: Any, name: str) -> float:
    """Convert a cut to the column frame while its a and h are available."""
    if np.ma.is_masked(value):
        raise ValueError(f"{name} requires an unmasked value.")
    unit = column.units if units.has_units(column) else None
    if unit is not None and hasattr(column, "conversion_context"):
        try:
            if isinstance(value, str):
                value = units.Unit(value)
            if units.has_units(value) or units.is_unit(value):
                value = value.in_units(unit, **column.conversion_context())
        except (units.UnitsException, KeyError) as exc:
            raise ValueError(f"Incompatible {name} units.") from exc
    return _number(value, unit, name)


@dataclass(frozen=True, slots=True)
class StratifiedSample:
    """Selected rows with inclusion probabilities, inverse weights and per-stratum counts."""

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

    Pass a scalar column, for example log stellar mass. Bare edges share
    its units. Bins include their lower edges, and the last includes its
    upper edge too. Masked, nonfinite and out-of-range rows are ineligible.
    Use `ids=table.objects` to retain the identity of a detached Study.
    The inverse sampling weights sum to the number of eligible objects.
    """
    x = _real_column(values, "values")
    keys = _identities(ids, len(x))
    cap = as_integer(per_bin, "per_bin")
    seed = as_integer(seed, "seed", 0)
    rng = np.random.default_rng(seed)
    cuts = _real_column(edges, "edges")
    if units.has_units(edges):
        if not units.has_units(values):
            raise ValueError("Unit-bearing edges require a unit-bearing column.")
        cuts *= _column_number(getattr(edges, "units", None), values, "edges")
    if cuts.size < 2 or not np.isfinite(cuts).all():
        raise ValueError("Expected at least two finite bin edges.")
    axis = BinAxis("stratum", "stratum", cuts[:-1], cuts[1:], include_rightmost=True)
    group, valid = axis.assign(x)
    eligible = np.flatnonzero(valid)
    population = np.bincount(group[eligible], minlength=axis.nbins)
    selected = np.minimum(population, cap)
    ordered = eligible[group[eligible].argsort(kind="stable")]
    strata = np.split(ordered, population.cumsum()[:-1])
    draws = [rows if len(rows) <= cap else rng.choice(rows, cap, replace=False) for rows in strata]
    indices = np.concatenate(draws)
    bins = group[indices]
    probability = selected[bins] / population[bins]
    return StratifiedSample(
        indices, tuple(keys[i] for i in indices), probability, 1 / probability, population, selected, seed
    )


@dataclass(frozen=True, slots=True)
class ControlMatch:
    """One requested draw. Offsets are control minus target in the original column units."""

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
    valid = ~np.ma.getmaskarray(column)
    valid &= np.array([not _missing(value) for value in values], dtype=bool)
    return values, valid


def _eligible_controls(columns: Mapping[str, Any], limits: Mapping[str, tuple[Any, Any]], size: int) -> np.ndarray:
    eligible = np.ones(size, dtype=bool)
    for key, (lower, upper) in limits.items():
        col = columns[key]
        x = _real_column(col, key)
        low = _column_number(lower, col, key) if lower is not None else -np.inf
        high = _column_number(upper, col, key) if upper is not None else np.inf
        if low > high:
            raise ValueError(f"Reversed control limits for {key}.")
        eligible &= np.isfinite(x) & (x >= low) & (x <= high)
    return eligible


def _draw(
    rows: np.ndarray,
    values: np.ndarray,
    target: int,
    scale: np.ndarray,
    bounds: np.ndarray,
    count: int,
    method: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    delta = values[rows] - values[target]
    within = np.all(np.abs(delta) <= bounds, axis=1)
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
        scale[j] = _column_number(width, columns[key], key)
        if key in calipers:
            bounds[j] = _column_number(calipers[key], columns[key], key)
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
    keys = _identities(ids, size)
    target_rows = _rows(targets, size, "targets")
    controls_mask = np.zeros(size, dtype=bool)
    controls_mask[_rows(controls, size, "controls")] = True
    controls_mask &= _eligible_controls(columns, limits, size)

    values = np.column_stack([_real_column(columns[key], key) for key in scales])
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
            rows, offsets, distances = _draw(np.flatnonzero(mask), values, i, scale, bounds, count, method, rng)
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
