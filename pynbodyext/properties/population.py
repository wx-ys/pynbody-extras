"""Population statistics on detached columns and radial profiles."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units as pu
from pynbody.array import SimArray

from pynbodyext.calculate import BinAxis, BinNDResult, SavedBins
from pynbodyext.calculate.study.table import SavedResultRef, StudyTable
from pynbodyext.util._integers import as_integer

from ._gas import _boundaries, temperature_cuts
from .events import _number

__all__ = [
    "ConditionalPercentiles",
    "MassFunction",
    "ProfileStack",
    "StarFormingSequence",
    "conditional_percentiles",
    "mass_function",
    "stack_profiles",
    "star_forming_sequence",
]


def _unit(x: Any) -> Any:
    return x.units if pu.has_units(x) else None


def _array(x: Any, name: str, target: Any = None, *, vector: bool = True) -> np.ndarray:
    """Convert before doing arithmetic. Detached masked columns store units separately."""
    raw = np.asarray(x)
    if raw.dtype.kind not in "iuf" or (vector and raw.ndim != 1):
        raise ValueError(f"{name} must contain real values of the expected dimension.")
    values = np.asarray(raw, dtype=float)
    if np.ma.isMaskedArray(x):
        values = np.where(np.ma.getmaskarray(x), np.nan, values)
    if target is not None and pu.has_units(x):
        try:
            factor = x.units.ratio(target, **(x.conversion_context() if hasattr(x, "conversion_context") else {}))
        except (pu.UnitsException, KeyError) as exc:
            raise ValueError(f"Incompatible units for {name}.") from exc
        values = values * factor
    return values


def _axis(edges: ArrayLike, unit: Any = "1") -> tuple[np.ndarray, BinAxis]:
    bounds = _boundaries(_array(edges, "edges", unit), "edges").copy()
    if len(bounds) < 2:
        raise ValueError("Provide at least two bin edges.")
    return bounds, BinAxis("sample", "sample", bounds[:-1], bounds[1:], include_rightmost=True)


def _levels(percentiles: Iterable[float]) -> tuple[float, ...]:
    levels = tuple(_number(p, None, "percentile") for p in percentiles)
    if not levels or not all(0 <= p <= 100 for p in levels):
        raise ValueError("Provide percentiles in [0, 100].")
    return levels


def _with_unit(values: np.ndarray, unit: Any) -> np.ndarray:
    return SimArray(values, unit) if unit is not None else values


def _log_mass(mass: ArrayLike) -> np.ndarray:
    m = _array(mass, "mass", "Msol")
    if np.any(m < 0) or np.any(np.isinf(m)):
        raise ValueError("Mass must be nonnegative and finite or missing.")
    return np.log10(m, where=m > 0, out=np.where(m == 0, -np.inf, np.nan))


def _groups(index: np.ndarray, size: int) -> Iterable[np.ndarray]:
    """Group valid row indices once, preserving input order within bins."""
    rows = np.flatnonzero(index >= 0)
    order = np.argsort(index[rows], kind="stable")
    ends = np.cumsum(np.bincount(index[rows], minlength=size))
    return np.split(rows[order], ends[:-1])


@dataclass(frozen=True, slots=True, eq=False)
class MassFunction:
    """Counts and weighted comoving number densities per dex of log10(M/Msol)."""

    log_edges: np.ndarray
    counts: np.ndarray
    density: SimArray
    volume_mpc3: float
    missing: int
    zero_mass: int
    outside: int


def mass_function(
    mass: ArrayLike, log_edges: ArrayLike, *, volume_mpc3: float | SimArray, weights: ArrayLike | None = None
) -> MassFunction:
    """Estimate dN/(dV dlog10 M) for a sample with known effective comoving volume.

    Bare masses are in Msol, volume in comoving Mpc^3. The caller supplies
    any required scale-factor and selection corrections. Optional inverse
    sampling probabilities multiply counts only in the density estimate.
    Bins are left-closed and include the final right edge. Zero mass,
    missing mass and positive out-of-range mass are counted separately.
    """
    if np.ma.is_masked(volume_mpc3):
        raise ValueError("volume_mpc3 cannot be masked.")
    volume = _number(volume_mpc3, "Mpc^3", "volume_mpc3")
    if volume <= 0:
        raise ValueError("volume_mpc3 must be positive.")
    log_m = _log_mass(mass)
    edges, axis = _axis(log_edges)
    index, inside = axis.assign(log_m)
    counts = np.bincount(index[inside], minlength=axis.nbins)
    weighted = counts.astype(float)
    if weights is not None:
        w = _array(weights, "weights", "1")
        if w.shape != log_m.shape or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError("Provide a finite nonnegative weight for every row.")
        weighted = np.asarray([math.fsum(w[rows]) for rows in _groups(index, axis.nbins)])
    density = SimArray(weighted / volume / np.diff(edges), "Mpc^-3")
    return MassFunction(
        edges,
        counts,
        density,
        volume,
        int(np.isnan(log_m).sum()),
        int(np.isneginf(log_m).sum()),
        int(np.count_nonzero(np.isfinite(log_m) & ~inside)),
    )


@dataclass(frozen=True, slots=True, eq=False)
class ConditionalPercentiles:
    """Percentile-by-bin values, population with valid x and count with valid x and y."""

    edges: np.ndarray
    percentiles: tuple[float, ...]
    values: np.ndarray
    population: np.ndarray
    counts: np.ndarray


def conditional_percentiles(
    x: ArrayLike, y: ArrayLike, edges: ArrayLike, *, percentiles: Iterable[float] = (16, 50, 84)
) -> ConditionalPercentiles:
    """Summarize y in bins of x, preserving units and ignoring masked or nonfinite measurements.

    Supply edges in x units or as a compatible SimArray. The last edge
    is included. Linear sample percentiles give each object equal weight.
    """
    bounds, axis = _axis(edges, _unit(x) or "1")
    index, inside = axis.assign(_array(x, "x"))
    values = _array(y, "y")
    if index.shape != values.shape:
        raise ValueError("x and y must have the same number of rows.")
    levels = _levels(percentiles)
    population = np.bincount(index[inside], minlength=axis.nbins)
    counts = np.zeros(axis.nbins, dtype=np.intp)
    output = np.full((len(levels), axis.nbins), np.nan)
    for i, rows in enumerate(_groups(index, axis.nbins)):
        sample = values[rows]
        sample = sample[np.isfinite(sample)]
        counts[i] = len(sample)
        if len(sample):
            output[:, i] = np.percentile(sample, levels)
    return ConditionalPercentiles(
        _with_unit(bounds, _unit(x)), levels, _with_unit(output, _unit(y)), population, counts
    )


@dataclass(frozen=True, slots=True, eq=False)
class StarFormingSequence:
    """Binned log10(sSFR / yr^-1), row-aligned offsets and per-bin quenched fractions."""

    log_edges: np.ndarray
    log_ssfr: np.ndarray
    reference_counts: np.ndarray
    offset_dex: np.ndarray
    counts: np.ndarray
    quenched: np.ndarray
    quenched_fraction: np.ndarray


def star_forming_sequence(
    mass: ArrayLike,
    sfr: ArrayLike,
    log_edges: ArrayLike,
    *,
    reference: ArrayLike | None = None,
    min_count: int = 1,
    quenched_below: float = -1.0,
) -> StarFormingSequence:
    """Measure offsets from a specified sample's median log specific SFR at fixed stellar mass.

    Bare mass and SFR are in Msol and Msol/yr. Use a boolean reference mask
    for an independently selected star-forming sample. The default uses all
    positive SFRs. Each bin needs at least min_count such reference objects.
    In calibrated bins a true zero SFR has offset -inf and is quenched.
    Missing values, zero masses and uncalibrated bins have NaN offsets and
    are excluded from the denominator. The dex threshold is strict.
    """
    minimum = as_integer(min_count, "min_count")
    threshold = _number(quenched_below, None, "quenched_below")
    log_m = _log_mass(mass)
    rates = _array(sfr, "sfr", "Msol yr^-1")
    if rates.shape != log_m.shape or np.any(rates < 0) or np.any(np.isinf(rates)):
        raise ValueError("Provide a nonnegative SFR or missing value per mass.")
    selected = np.ones(len(rates), dtype=bool) if reference is None else np.ma.filled(np.asanyarray(reference), False)
    if selected.shape != rates.shape or selected.dtype.kind != "b":
        raise ValueError("reference must be a boolean mask with one entry per mass.")
    edges, axis = _axis(log_edges)
    index, inside = axis.assign(log_m)
    positive = inside & (rates > 0)
    log_ssfr = np.full(len(rates), np.nan)
    log_ssfr[positive] = np.log10(rates[positive]) - log_m[positive]
    sample = conditional_percentiles(log_m, np.where(selected, log_ssfr, np.nan), edges, percentiles=[50])
    baseline = np.where(sample.counts >= minimum, sample.values[0], np.nan)
    usable = inside & np.isfinite(rates) & np.isfinite(baseline[index])
    log_ssfr[usable & (rates == 0)] = -np.inf
    offsets = np.full(len(rates), np.nan)
    offsets[usable] = log_ssfr[usable] - baseline[index[usable]]
    counts = np.bincount(index[usable], minlength=axis.nbins)
    quenched = np.bincount(index[usable & (offsets < threshold)], minlength=axis.nbins)
    fraction = np.divide(quenched, counts, out=np.full(axis.nbins, np.nan), where=counts > 0)
    return StarFormingSequence(edges, baseline, sample.counts, offsets, counts, quenched, fraction)


@dataclass(frozen=True, slots=True, eq=False)
class ProfileStack:
    """Equal-object percentiles and counts on a shared radial grid, retaining study receipts."""

    edges: np.ndarray
    temperature_cuts: SimArray | None
    percentiles: tuple[float, ...]
    values: np.ndarray
    counts: np.ndarray
    population: int
    refs: tuple[SavedResultRef | None, ...]
    log_edges: np.ndarray | None
    mass_counts: np.ndarray | None


def _profile_grid(profile: Any) -> tuple[np.ndarray, np.ndarray | None, Any]:
    if isinstance(profile, (SavedBins, BinNDResult)):
        axis = profile.axes[0]
        if profile.ndim != 1 or axis.prop not in ("r", "rxy") or not axis.is_continuous:
            raise ValueError("Expected a continuous radial grid.")
        return _array(axis.edges, "edges", "kpc"), None, (axis.prop, axis.include_rightmost)
    if not isinstance(profile, Mapping):
        raise ValueError("Expected radial bins or a profile mapping.")
    cuts = None
    if "temperature_cuts" in profile:
        cuts = temperature_cuts(_array(profile["temperature_cuts"], "temperature_cuts", "K"))
    if "radial_edges" in profile:
        return (
            _array(profile["radial_edges"], "radial_edges", "kpc"),
            cuts,
            ("radial_edges", profile.get("profile_definition")),
        )
    lo = _array(profile["r_min"], "r_min", "kpc")
    hi = _array(profile["r_max"], "r_max", "kpc")
    if not len(lo) or lo.shape != hi.shape or not np.array_equal(lo[1:], hi[:-1]):
        raise ValueError("Expected contiguous radial grid boundaries.")
    return np.append(lo, hi[-1]), cuts, ("bounds", profile.get("profile_definition"))


def _profiles(
    profiles: StudyTable | Iterable[Any], label: str | None
) -> tuple[list[Any], tuple[SavedResultRef | None, ...]]:
    if isinstance(profiles, StudyTable):
        if not label or label not in profiles.calculations:
            raise ValueError("A study profile label is required.")
        cells = [row.cell(label) for row in profiles]
        return [c.value if c.has_value else None for c in cells], tuple(c.ref for c in cells)
    if label is not None:
        raise ValueError("label applies only to a StudyTable.")
    rows = list(profiles)
    return rows, (None,) * len(rows)


def _coarsen(values: np.ndarray, source: np.ndarray, target: np.ndarray, weights: Any) -> np.ndarray:
    """Merge whole annuli only. Never infer a distribution inside an input bin."""
    index = []
    for edge in target:
        matches = np.flatnonzero(np.isclose(source, edge, rtol=1e-12, atol=0))
        if len(matches) != 1:
            raise ValueError("New boundaries must coincide with unique source boundaries.")
        index.append(int(matches[0]))
    if np.any(np.diff(index) <= 0):
        raise ValueError("New boundaries must select distinct input intervals.")
    slices = [slice(left, right) for left, right in zip(index[:-1], index[1:], strict=True)]
    if weights is None:
        return np.stack([np.sum(values[s], axis=0) for s in slices])
    w = _array(weights, "weight", vector=False)
    if w.shape != values.shape or np.any(w < 0) or np.any(np.isinf(w)):
        raise ValueError("Expected nonnegative weights matching the profile shape.")
    # Missing values have no effect at exactly zero weight. At positive
    # or missing weight the entire merged mean for that cell is unknown.
    numerator = np.multiply(values, w, out=np.zeros_like(values), where=w != 0)
    sums = np.stack([np.sum(numerator[s], axis=0) for s in slices])
    totals = np.stack([np.sum(w[s], axis=0) for s in slices])
    return np.divide(sums, totals, out=np.full_like(sums, np.nan), where=totals > 0)


def _profile_percentiles(array: np.ndarray, levels: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    counts = np.isfinite(array).sum(axis=0)
    result = np.full((len(levels), *counts.shape), np.nan)
    for idx in np.ndindex(counts.shape):
        if counts[idx]:
            column = array[(slice(None), *idx)]
            result[(slice(None), *idx)] = np.percentile(column[np.isfinite(column)], levels)
    return result, counts


def _radial_field(profile: Any, field: str) -> Any:
    """Move declared ring axes first, rejecting non-profile outputs of the same length."""
    if isinstance(profile, Mapping) and "profile_axes" in profile:
        if field not in profile["profile_axes"]:
            raise ValueError(f"{field} is not a radial measurement.")
        return np.moveaxis(profile[field], profile["profile_axes"][field], 0)
    return profile[field]


def _aligned_profiles(
    rows: list[Any], field: str, scales_kpc: ArrayLike | None, coarsen_to: ArrayLike | None, weight_field: str | None
) -> tuple[np.ndarray, SimArray | None, np.ndarray, list[int]]:
    """Collect only available rows and preserve their original row indices."""
    if weight_field is not None and coarsen_to is None:
        raise ValueError("weight_field requires coarsen_to.")
    target = None
    if coarsen_to is not None:
        target, _ = _axis(coarsen_to, "kpc" if scales_kpc is None else "1")
    scales = np.ones(len(rows)) if scales_kpc is None else _array(scales_kpc, "scales_kpc", "kpc")
    if len(scales) != len(rows):
        raise ValueError("Provide one scale per input row.")
    samples: list[np.ndarray] = []
    unit = cuts = grid = kind = None
    available = []
    for i, (profile, scale) in enumerate(zip(rows, scales, strict=True)):
        if profile is None:
            continue
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Each available profile needs a positive, finite scale.")
        edges, phases, geometry = _profile_grid(profile)
        current = _boundaries(edges / scale, "radial grid")
        if len(current) < 2 or current[0] < 0:
            raise ValueError("A radial grid must contain at least two nonnegative edges.")
        data = _radial_field(profile, field)
        if not samples:
            unit, cuts, grid, kind = _unit(data), phases, current if target is None else target, geometry
        if geometry != kind:
            raise ValueError("All profiles require the same radial grid and measurement definition.")
        if grid is None or (
            target is None and (grid.shape != current.shape or not np.allclose(grid, current, atol=0, rtol=1e-12))
        ):
            raise ValueError("All profiles require the same radial grid.")
        if (cuts is None) != (phases is None) or (
            cuts is not None
            and phases is not None
            and (cuts.shape != phases.shape or not np.allclose(cuts, phases, atol=0, rtol=1e-12))
        ):
            raise ValueError("All profiles require matching temperature phases.")
        if (unit is None) != (_unit(data) is None):
            raise ValueError("Cannot combine fields with and without units.")
        values = _array(data, field, unit, vector=False)
        if not values.ndim or len(values) != len(current) - 1 or (samples and samples[0].shape[1:] != values.shape[1:]):
            raise ValueError("Profile shapes must match the grid and each other.")
        if target is not None:
            weights = _radial_field(profile, weight_field) if weight_field is not None else None
            values = _coarsen(values, current, target, weights)
        samples.append(values)
        available.append(i)
    if grid is None:
        raise ValueError("At least one profile is required.")
    radii = SimArray(grid, "kpc") if scales_kpc is None else grid
    phases_k = SimArray(cuts, "K") if cuts is not None else None
    return radii, phases_k, _with_unit(np.stack(samples), unit), available


def stack_profiles(
    profiles: StudyTable | Iterable[Any],
    field: str,
    *,
    label: str | None = None,
    scales_kpc: ArrayLike | None = None,
    percentiles: Iterable[float] = (16, 50, 84),
    mass: ArrayLike | str | None = None,
    log_edges: ArrayLike | None = None,
    coarsen_to: ArrayLike | None = None,
    weight_field: str | None = None,
) -> ProfileStack:
    """Stack comparable radial measurements without interpolation.

    Accept one Study column (label required) or an iterable of radial bins
    or result dictionaries. Use None for an unavailable profile. Radii are
    in kpc unless divided by a positive radius per input row, e.g. R200.
    All resulting edges, phase cuts and field shapes must agree. Select
    comparable apertures, geometry, directions and weights before stacking.
    Percentile is the leading result dimension. Counts exclude masked and
    nonfinite entries at each position, but include genuine zero values.

    Supply linear masses or a Study mass label with log_edges to insert
    a mass dimension before the radial dimension. mass_counts includes
    eligible objects without profiles. population includes all input rows.

    coarsen_to accepts a subset of existing edges in the output radius
    units. By default this sums additive quantities. For linear weighted
    means also specify the field of original per-bin weight totals. Each
    object's bins are combined before computing equal-object percentiles.
    For ratios or log abundances recompute from the underlying totals.
    """
    rows, refs = _profiles(profiles, label)
    levels = _levels(percentiles)
    if (mass is None) != (log_edges is None):
        raise ValueError("Provide mass and log_edges together.")
    if isinstance(mass, str):
        if not isinstance(profiles, StudyTable):
            raise ValueError("A mass label requires a StudyTable.")
        mass = profiles.column(mass)
    radii, cuts, data, available = _aligned_profiles(rows, field, scales_kpc, coarsen_to, weight_field)
    array = np.asarray(data)
    bounds = mass_counts = None
    if mass is None or log_edges is None:
        result, counts = _profile_percentiles(array, levels)
    else:
        bounds, axis = _axis(log_edges)
        log_m = _log_mass(mass)
        if len(log_m) != len(rows):
            raise ValueError("Provide one mass per input row.")
        groups, inside = axis.assign(log_m)
        mass_counts = np.bincount(groups[inside], minlength=axis.nbins)
        bins = [_profile_percentiles(array[s], levels) for s in _groups(groups[available], axis.nbins)]
        result = np.stack([b[0] for b in bins], axis=1)
        counts = np.stack([b[1] for b in bins])
    return ProfileStack(
        radii, cuts, levels, _with_unit(result, _unit(data)), counts, len(rows), refs, bounds, mass_counts
    )
