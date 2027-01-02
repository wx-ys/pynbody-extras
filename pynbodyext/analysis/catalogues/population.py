"""Population statistics on detached columns and radial profiles."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody.array import SimArray

from pynbodyext.calculate.study.table import SavedResultRef, StudyTable
from pynbodyext.kernels.catalogue import (
    column_unit,
    column_values,
    percentile_levels,
    quantity_value,
    values_in_column,
    with_unit,
)
from pynbodyext.kernels.catalogue_groups import group_rows, sample_axis
from pynbodyext.kernels.gas import temperature_cuts
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import increasing_edges as _boundaries, linear_percentiles, physical_unit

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


def _log_mass(mass: ArrayLike) -> np.ndarray:
    m = column_values(mass, "mass", "Msol")
    if np.any(m < 0) or np.any(np.isinf(m)):
        raise ValueError("Mass must be nonnegative and finite or missing.")
    return np.log10(m, where=m > 0, out=np.where(m == 0, -np.inf, np.nan))


@dataclass(frozen=True, slots=True, eq=False)
class MassFunction:
    """Counts and weighted comoving number densities per dex of log10(M/Msol).

    Attributes
    ----------
    log_edges : ndarray
        Bin boundaries in log10(M/Msol).
    counts : ndarray
        Unweighted object count per mass bin.
    density : SimArray
        Weighted abundance in comoving Mpc⁻³ per dex.
    volume_mpc3 : float
        Comoving volume in Mpc³ used for normalization.
    missing : int
        Rows with unavailable mass.
    zero_mass : int
        Rows with exactly zero mass.
    outside : int
        Positive masses beyond the supplied bins.

    See Also
    --------
    mass_function : Bin positive masses and apply selection weights.

    Notes
    -----
    Integrating density over log mass and multiplying by volume recovers the in-range sum of
    weights. It recovers the raw count only for unit weights or an equivalent sum.

    Examples
    --------
    >>> from pynbodyext.properties import mass_function
    >>> bins = mass_function([0, 1e8, 1e12], [8, 10], volume_mpc3=2)
    >>> assert (bins.zero_mass, bins.outside, float(bins.density[0])) == (1, 1, 0.25)
    """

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

    Parameters
    ----------
    mass : array-like
        One linear mass per object in solar masses, or a convertible array.
    log_edges : array-like
        Increasing boundaries in log10(M/Msol).
    volume_mpc3 : scalar
        Positive effective comoving volume in cubic Mpc.
    weights : array-like, optional
        Nonnegative row weights, default one.

    Returns
    -------
    MassFunction
        Raw counts, weighted density in Mpc^-3 per dex, and separate zero_mass, outside and missing
        counts.

    See Also
    --------
    stratified_sample : Supply weights for a stratified subsample.

    Notes
    -----
    For bin i, density_i = sum(weights_i) / (volume_mpc3 * width_i) using each actual
    logarithmic width. Raw counts retain the observed sample size.

    Bare masses are in Msol, volume in comoving Mpc^3. The caller supplies
    any required scale-factor and selection corrections. Optional inverse
    sampling probabilities multiply counts only in the density estimate.
    Bins are left-closed and include the final right edge. Zero mass,
    missing mass and positive out-of-range mass are counted separately.

    Examples
    --------
    >>> from pynbodyext.properties import mass_function
    >>> mf = mass_function([1e8, 1e9, 1e11], [8, 9, 11], volume_mpc3=2, weights=[1, 2, 4])
    >>> assert list(mf.counts) == [1, 2]
    >>> assert float(mf.density[1]) == 1.5
    """
    volume = quantity_value(volume_mpc3, "Mpc^3", "volume_mpc3")
    if volume <= 0:
        raise ValueError("volume_mpc3 must be positive.")
    log_m = _log_mass(mass)
    edges, axis = sample_axis(log_edges)
    index, inside = axis.assign(log_m)
    if weights is None:
        counts = np.bincount(index[inside], minlength=axis.nbins)
        weighted = counts.astype(float)
    else:
        w = column_values(weights, "weights", "1")
        if w.shape != log_m.shape or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError("Provide a finite nonnegative weight for every row.")
        counts, groups = group_rows(index, axis.nbins)
        weighted = np.asarray([math.fsum(w[rows]) for rows in groups])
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
    """Percentile-by-bin values, population with valid x and count with valid x and y.

    Attributes
    ----------
    edges : ndarray
        Bin boundaries in the conditioning variable's units.
    percentiles : tuple of float
        Requested levels in percent.
    values : ndarray
        Response values in level-by-bin order, NaN for empty samples.
    population : ndarray
        Rows assigned by the conditioning variable alone.
    counts : ndarray
        Assigned rows with a finite response.

    See Also
    --------
    conditional_percentiles : Estimate the conditional distribution of a response.

    Notes
    -----
    The difference population − counts measures missing responses within each bin. Percentiles
    assign equal weight to finite rows.

    Examples
    --------
    >>> from pynbodyext.properties import conditional_percentiles
    >>> stats = conditional_percentiles([1, 1], [4.0, float("nan")], [0, 2], percentiles=[50])
    >>> assert stats.values[0, 0] == 4 and stats.population[0] - stats.counts[0] == 1
    """

    edges: np.ndarray
    percentiles: tuple[float, ...]
    values: np.ndarray
    population: np.ndarray
    counts: np.ndarray


def _group_percentiles(
    index: np.ndarray, size: int, values: np.ndarray, levels: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep bin membership separate from the count of finite measurements."""
    population, groups = group_rows(index, size)
    counts = np.zeros(size, dtype=np.intp)
    output = np.full((len(levels), size), np.nan)
    for i, rows in enumerate(groups):
        sample = values[rows]
        sample = sample[np.isfinite(sample)]
        counts[i] = len(sample)
        if len(sample):
            output[:, i] = linear_percentiles(sample, levels)
    return output, population, counts


def conditional_percentiles(
    x: ArrayLike, y: ArrayLike, edges: ArrayLike, *, percentiles: Iterable[float] = (16, 50, 84)
) -> ConditionalPercentiles:
    """Summarize y in bins of x, preserving units and ignoring masked or nonfinite measurements.

    Parameters
    ----------
    x : array-like
        One binning coordinate per object.
    y : array-like
        Row-aligned scalar response.
    edges : array-like
        Increasing boundaries in the units of x.
    percentiles : iterable of float
        Levels in [0, 100], default 16, 50 and 84.

    Returns
    -------
    ConditionalPercentiles
        Values by level and bin in y units, with population and finite-pair counts. Empty bins have
        NaN values.

    See Also
    --------
    stratified_sample : Draw objects in matching strata.

    Notes
    -----
    For N finite responses in a bin, interpolate the sorted sample at zero-based index (N - 1)
    p/100. The percentile spread describes the population, without estimating sampling errors.

    Supply edges in x units or as a compatible SimArray. The last edge
    is included. Linear sample percentiles give each object equal weight.

    Examples
    --------
    >>> from pynbodyext.properties import conditional_percentiles
    >>> s = conditional_percentiles([1, 1, 2], [2.0, 4.0, float("nan")], [0, 2], percentiles=[50])
    >>> assert s.values[0, 0] == 3 and s.population[0] == 3 and s.counts[0] == 2
    """
    unit = column_unit(x)
    if unit is not None:
        edges = values_in_column(edges, x, "edges")
    bounds, axis = sample_axis(edges, unit or "1")
    index, _ = axis.assign(column_values(x, "x"))
    values = column_values(y, "y")
    if index.shape != values.shape:
        raise ValueError("x and y must have the same number of rows.")
    levels = percentile_levels(percentiles)
    output, population, counts = _group_percentiles(index, axis.nbins, values, levels)
    return ConditionalPercentiles(
        with_unit(bounds, unit, source=x), levels, with_unit(output, column_unit(y), source=y), population, counts
    )


@dataclass(frozen=True, slots=True, eq=False)
class StarFormingSequence:
    """Binned log10(sSFR / yr^-1), row-aligned offsets and per-bin quenched fractions.

    Attributes
    ----------
    log_edges : ndarray
        Stellar mass bin edges in log10(M/Msol).
    log_ssfr : ndarray
        Median log specific rate per reference bin, NaN for insufficient calibration.
    reference_counts : ndarray
        Finite reference sample size per bin.
    offset_dex : ndarray
        Log rate minus reference median per input row, NaN when unavailable.
    counts : ndarray
        Usable rows per bin, including measured zero rates.
    quenched : ndarray
        Rows strictly below the offset threshold in each bin.
    quenched_fraction : ndarray
        Quenched count divided by usable count, NaN when empty.

    See Also
    --------
    star_forming_sequence : Estimate a baseline from a reference selection.

    Notes
    -----
    A measured zero star formation rate gives a negative infinite offset in a calibrated bin.
    Missing measurements are excluded from the denominator.

    Examples
    --------
    >>> from pynbodyext.properties import star_forming_sequence
    >>> s = star_forming_sequence([1e9, 1e9], [1.0, 0.0], [8, 10])
    >>> assert s.log_ssfr[0] == -9 and s.offset_dex[1] == -float("inf")
    """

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

    Parameters
    ----------
    mass : array-like
        Stellar mass in solar masses per object.
    sfr : array-like
        Aligned SFR in solar masses per year.
    log_edges : array-like
        Stellar mass edges in log10(M/Msol).
    reference : array-like of bool, optional
        Reference population mask for the median.
    min_count : int
        Minimum reference count per bin, default one.
    quenched_below : float
        Strict offset threshold in dex, default -1.

    Returns
    -------
    StarFormingSequence
        Binned baseline and reference counts, offsets per row and quenched counts and fractions per
        bin.

    See Also
    --------
    conditional_percentiles : Estimate other quantiles for a chosen reference.

    Notes
    -----
    Subtract the reference median of log10(SFR/M) in each mass bin from each galaxy's own log
    specific rate.

    Bare mass and SFR are in Msol and Msol/yr. Use a boolean reference mask
    for an independently selected star-forming sample. The default uses all
    positive SFRs. Each bin needs at least min_count such reference objects.
    In calibrated bins a true zero SFR has offset -inf and is quenched.
    Missing values, zero masses and uncalibrated bins have NaN offsets and
    are excluded from the denominator. The dex threshold is strict.

    Examples
    --------
    >>> from pynbodyext.properties import star_forming_sequence
    >>> seq = star_forming_sequence([1e9, 1e9], [1.0, 0.0], [8, 10])
    >>> assert seq.offset_dex[0] == 0 and seq.quenched_fraction[0] == 0.5
    """
    minimum = as_integer(min_count, "min_count")
    threshold = quantity_value(quenched_below, None, "quenched_below")
    log_m = _log_mass(mass)
    rates = column_values(sfr, "sfr", "Msol yr^-1")
    if rates.shape != log_m.shape or np.any(rates < 0) or np.any(np.isinf(rates)):
        raise ValueError("Provide a nonnegative SFR or missing value per mass.")
    selected = np.ones(len(rates), dtype=bool) if reference is None else np.ma.filled(np.asanyarray(reference), False)
    if selected.shape != rates.shape or selected.dtype.kind != "b":
        raise ValueError("reference must be a boolean mask with one entry per mass.")
    edges, axis = sample_axis(log_edges)
    index, inside = axis.assign(log_m)
    positive = inside & (rates > 0)
    log_ssfr = np.full(len(rates), np.nan)
    log_ssfr[positive] = np.log10(rates[positive]) - log_m[positive]
    reference_values = np.where(selected, log_ssfr, np.nan)
    medians, _, reference_counts = _group_percentiles(index, axis.nbins, reference_values, (50.0,))
    baseline = np.where(reference_counts >= minimum, medians[0], np.nan)
    usable = inside & np.isfinite(rates) & np.isfinite(baseline[index])
    log_ssfr[usable & (rates == 0)] = -np.inf
    offsets = np.full(len(rates), np.nan)
    offsets[usable] = log_ssfr[usable] - baseline[index[usable]]
    # Subtracting two log rates can move an exact dex boundary by one
    # rounding step of either operand. Never include -inf in this test.
    measured = usable & positive
    error = np.abs(np.spacing(log_ssfr[measured])) + np.abs(np.spacing(baseline[index[measured]]))
    at_cut = np.abs(offsets[measured] - threshold) <= error
    offsets[np.flatnonzero(measured)[at_cut]] = threshold
    counts = np.bincount(index[usable], minlength=axis.nbins)
    quenched = np.bincount(index[usable & (offsets < threshold)], minlength=axis.nbins)
    fraction = np.divide(quenched, counts, out=np.full(axis.nbins, np.nan), where=counts > 0)
    return StarFormingSequence(edges, baseline, reference_counts, offsets, counts, quenched, fraction)


@dataclass(frozen=True, slots=True, eq=False)
class ProfileStack:
    """Equal-object percentiles and counts on a shared radial grid, retaining study receipts.

    Attributes
    ----------
    edges : ndarray
        Shared radial boundaries in output radius units.
    temperature_cuts : SimArray or None
        Phase boundaries for temperature-resolved measurements.
    percentiles : tuple of float
        Requested levels in percent.
    values : ndarray
        Percentiles by level, optional mass bin, radial bin and trailing field dimensions.
    counts : ndarray
        Finite contributing objects on the same grid without the level dimension.
    population : int
        Total input rows including missing profiles.
    refs : tuple
        Original result reference or None for each input row.
    log_edges : ndarray or None
        Optional grouping boundaries in log10(M/Msol).
    mass_counts : ndarray or None
        Objects in each mass group before requiring profiles.

    See Also
    --------
    stack_profiles : Bring compatible radial profiles to a common grid.

    Notes
    -----
    Every available object contributes equally within a cell. Compare counts with mass_counts to
    detect radius-dependent coverage.

    Examples
    --------
    >>> from pynbodyext.properties import stack_profiles
    >>> rows = [{"radial_edges": [0, 1, 2], "T": [2.0, 4.0]}, {"radial_edges": [0, 1, 2], "T": [4.0, 6.0]}]
    >>> s = stack_profiles(rows, "T", percentiles=[50])
    >>> assert s.counts.tolist() == [2, 2] and s.values[0, 1] == 5
    """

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
    if not isinstance(profile, Mapping):
        from pynbodyext.calculate.bins.archive import SavedBins
        from pynbodyext.calculate.bins.result import BinNDResult

        if not isinstance(profile, (SavedBins, BinNDResult)):
            raise ValueError("Expected radial bins or a profile mapping.")
        axis = profile.axes[0]
        if profile.ndim != 1 or axis.prop not in ("r", "rxy") or not axis.is_continuous:
            raise ValueError("Expected a continuous radial grid.")
        return column_values(axis.edges, "edges", "kpc"), None, (axis.prop, axis.include_rightmost)
    cuts = None
    if "temperature_cuts" in profile:
        cuts = temperature_cuts(column_values(profile["temperature_cuts"], "temperature_cuts", "K"))
    if "radial_edges" in profile:
        return (
            column_values(profile["radial_edges"], "radial_edges", "kpc"),
            cuts,
            ("radial_edges", profile.get("profile_definition")),
        )
    lo = column_values(profile["r_min"], "r_min", "kpc")
    hi = column_values(profile["r_max"], "r_max", "kpc")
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
    w = column_values(weights, "weight", vector=False)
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
            result[(slice(None), *idx)] = linear_percentiles(column[np.isfinite(column)], levels)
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
        target, _ = sample_axis(coarsen_to, "kpc" if scales_kpc is None else "1")
    scales = np.ones(len(rows)) if scales_kpc is None else column_values(scales_kpc, "scales_kpc", "kpc")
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
            source_unit = column_unit(data)
            unit = physical_unit(source_unit) if source_unit is not None else None
            cuts, grid, kind = phases, current if target is None else target, geometry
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
        if (unit is None) != (column_unit(data) is None):
            raise ValueError("Cannot combine fields with and without units.")
        values = column_values(data, field, unit, vector=False)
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
    return radii, phases_k, with_unit(np.stack(samples), unit), available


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

    Parameters
    ----------
    profiles : iterable or StudyTable
        Aligned radial observations, with None for absent profiles.
    field : str
        Radial column to compare.
    label : str, optional
        Column name when using a study.
    scales_kpc : array-like, optional
        Positive scale lengths for normalized radii.
    percentiles : iterable of float
        Output levels in percent, default 16, 50 and 84.
    mass : array-like or str, optional
        Linear masses in Msol or study mass column.
    log_edges : array-like, optional
        Mass group boundaries in log10(M/Msol).
    coarsen_to : array-like, optional
        New boundaries selected from the measured edges.
    weight_field : str, optional
        Original weight totals for merging a linear mean.

    Returns
    -------
    ProfileStack
        Percentiles, counts and common boundaries with optional mass groups. Empty cells are NaN.

    See Also
    --------
    align_results : Include explicit epoch coordinates before stacking.

    Notes
    -----
    When coarsening means, combine complete shells using sum(w*x)/sum(w) within each object.
    Then give equal weight to each object's valid value.

    Accept one Study column (label required) or an iterable of radial bins
    or result dictionaries. Use None for an unavailable profile. Radii are
    in kpc unless divided by a positive radius per input row, e.g. R200.
    All resulting edges, phase cuts and field shapes must agree. Select
    comparable apertures, geometry, directions and weights before stacking.
    Each field uses its own snapshot to convert a and h factors into the
    first available field's physical unit. Missing context is an error.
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

    Examples
    --------
    >>> from pynbodyext.properties import stack_profiles
    >>> rows = [{"radial_edges": [0, 1, 2], "T": [2.0, 4.0]}, {"radial_edges": [0, 1, 2], "T": [4.0, 6.0]}]
    >>> s = stack_profiles(rows, "T", percentiles=[50])
    >>> assert s.values.tolist() == [[3, 5]]
    """
    rows, refs = _profiles(profiles, label)
    levels = percentile_levels(percentiles)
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
        bounds, axis = sample_axis(log_edges)
        log_m = _log_mass(mass)
        if len(log_m) != len(rows):
            raise ValueError("Provide one mass per input row.")
        groups, inside = axis.assign(log_m)
        mass_counts = np.bincount(groups[inside], minlength=axis.nbins)
        _, available_bins = group_rows(groups[available], axis.nbins)
        bins = [_profile_percentiles(array[s], levels) for s in available_bins]
        result = np.stack([b[0] for b in bins], axis=1)
        counts = np.stack([b[1] for b in bins])
    return ProfileStack(
        radii, cuts, levels, with_unit(result, column_unit(data)), counts, len(rows), refs, bounds, mass_counts
    )
