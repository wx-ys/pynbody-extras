"""Family-local catalogue membership, zoom contamination and tracer parents."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from pynbody.array import SimArray

from pynbodyext.kernels.catalogue import column_values
from pynbodyext.kernels.catalogue_groups import group_rows, sample_axis
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import integer_ids, match_ids

__all__ = [
    "ParticleMembership",
    "TracerParent",
    "ZoomContamination",
    "map_tracer_parents",
    "particle_membership",
    "zoom_contamination",
]


@dataclass(frozen=True, slots=True, eq=False)
class ParticleMembership:
    """Family rows, FoF and subhalo catalogue indices, and particle classes.

    Attributes
    ----------
    rows : ndarray
        Queried zero-based family rows in request order, with −1 for an unknown row.
    fof : ndarray
        Friends-of-friends index per query, or −1 without a match.
    subhalo : ndarray
        Bound subhalo index per query, or −1 without a match.
    category : ndarray
        One of central, satellite, diffuse, outside or unknown for each query.

    See Also
    --------
    particle_membership : Look up catalogue intervals for the family rows.

    Notes
    -----
    A particle inside a group but outside its subhaloes is diffuse. The clean mask removes
    satellite and unknown rows and can restrict to one group.

    Examples
    --------
    >>> from pynbodyext.properties import particle_membership
    >>> host = particle_membership(
    ...     [0, 2, 3],
    ...     family_size=4,
    ...     fof_offsets=[0],
    ...     fof_lengths=[3],
    ...     subhalo_offsets=[0],
    ...     subhalo_lengths=[2],
    ...     central_subhalos=[0],
    ... )
    >>> assert host.clean(fof=0).tolist() == [True, True, False]
    """

    rows: np.ndarray
    fof: np.ndarray
    subhalo: np.ndarray
    category: np.ndarray

    def clean(self, fof: int | None = None) -> np.ndarray:
        """Keep known nonsatellites, optionally restricting to a particular FoF.

        Parameters
        ----------
        fof : int, optional
            Nonnegative index of the required friends-of-friends group.

        Returns
        -------
        ndarray of bool
            Mask aligned with the queried rows, including repeated entries.

        See Also
        --------
        particle_membership : Obtain the row classifications and host indices.

        Notes
        -----
        Both satellite and unknown rows are excluded. Without a group
        restriction, the remaining rows include particles outside all hosts.

        Examples
        --------
        >>> from pynbodyext.properties import particle_membership
        >>> host = particle_membership(
        ...     [0, 1],
        ...     family_size=2,
        ...     fof_offsets=[0],
        ...     fof_lengths=[1],
        ...     subhalo_offsets=[0],
        ...     subhalo_lengths=[1],
        ...     central_subhalos=[0],
        ... )
        >>> assert host.clean().all() and host.clean(fof=0).tolist() == [True, False]
        """
        mask = (self.category != "satellite") & (self.category != "unknown")
        if fof is not None:
            mask &= self.fof == as_integer(fof, "fof", 0)
        return mask


def _indices(values: ArrayLike, name: str, minimum: int, maximum: int) -> np.ndarray:
    raw = integer_ids(values, name)
    if raw.size and (int(raw.min()) < minimum or int(raw.max()) > maximum):
        raise ValueError(f"{name} must lie in [{minimum}, {maximum}].")
    return raw.astype(np.int64, copy=False)


@dataclass(frozen=True, slots=True, eq=False)
class _Intervals:
    start: np.ndarray
    stop: np.ndarray
    owner: np.ndarray

    def lookup(self, rows: np.ndarray) -> np.ndarray:
        index = np.searchsorted(self.start, rows, side="right") - 1
        result = np.full(len(rows), -1, dtype=np.intp)
        if self.start.size:
            hit = (index >= 0) & (rows < self.stop[index])
            result[hit] = self.owner[index[hit]]
        return result


def _intervals(offsets: np.ndarray, lengths: ArrayLike, size: int) -> _Intervals:
    length = _indices(lengths, "lengths", 0, size)
    if len(offsets) != len(length) or np.any(length > size - offsets):
        raise ValueError("Each offset requires a length contained within the family.")
    members = np.flatnonzero(length)
    owner = members[np.argsort(offsets[members])]
    start = offsets[owner]
    stop = start + length[owner]
    if np.any(stop[:-1] > start[1:]):
        raise ValueError("Nonempty catalogue intervals must be disjoint.")
    return _Intervals(start, stop, owner)


def particle_membership(
    rows: ArrayLike,
    *,
    family_size: int,
    fof_offsets: ArrayLike,
    fof_lengths: ArrayLike,
    subhalo_offsets: ArrayLike,
    subhalo_lengths: ArrayLike,
    central_subhalos: ArrayLike,
) -> ParticleMembership:
    """Look up family-local row indices in two catalogues of contiguous ranges.

    Parameters
    ----------
    rows : array-like of int
        Zero-based row queries, with -1 for missing rows.
    family_size : int
        Total particle count in this family before selection.
    fof_offsets : array-like of int
        Start of each friends-of-friends group in family order.
    fof_lengths : array-like of int
        Member counts aligned with fof_offsets.
    subhalo_offsets : array-like of int
        Subhalo starts relative to the entire family.
    subhalo_lengths : array-like of int
        Subhalo counts in catalogue order.
    central_subhalos : array-like of int
        Designated central per group, or -1 if unknown.

    Returns
    -------
    ParticleMembership
        Query-aligned rows, fof, subhalo and category arrays.

    See Also
    --------
    map_tracer_parents : Attach these host labels to tracer parents.

    Notes
    -----
    For start s and length n a row i is a member exactly when s <= i < s + n. Reordering a
    selected snapshot invalidates catalogue offsets unless the original row labels are retained.

    All offsets and lengths refer to the same complete particle family.
    Nonempty ranges are half open. Zero lengths are ignored, including
    repeated offsets. Catalogue IDs are input row numbers. Supply the
    designated central subhalo row for every FoF, using -1 when unknown.
    Query rows can repeat, and -1 denotes an unavailable particle.

    The classes are central, satellite, diffuse (FoF only), outside (no
    FoF), and unknown (missing row or ambiguous central status). Absent
    catalogue indices are -1. Every populated subhalo must be fully
    contained in one FoF.

    Examples
    --------
    >>> from pynbodyext.properties import particle_membership
    >>> host = particle_membership(
    ...     [0, 2, 3],
    ...     family_size=4,
    ...     fof_offsets=[0],
    ...     fof_lengths=[3],
    ...     subhalo_offsets=[0],
    ...     subhalo_lengths=[2],
    ...     central_subhalos=[0],
    ... )
    >>> assert list(host.category) == ["central", "diffuse", "outside"]
    >>> assert list(host.subhalo) == [0, -1, -1]
    """
    size = as_integer(family_size, "family_size", 0)
    if size > np.iinfo(np.int64).max:
        raise ValueError("Family row indices must fit in signed 64 bits.")
    query = _indices(rows, "rows", -1, size - 1)
    groups = _indices(fof_offsets, "fof_offsets", 0, size)
    subs = _indices(subhalo_offsets, "subhalo_offsets", 0, size)
    fof = _intervals(groups, fof_lengths, size)
    sub = _intervals(subs, subhalo_lengths, size)
    central = _indices(central_subhalos, "central_subhalos", -1, len(subs) - 1)
    if len(central) != len(groups):
        raise ValueError("Provide one central subhalo index per FoF.")
    host = fof.lookup(sub.start)
    if np.any(host < 0) or np.any(fof.lookup(sub.stop - 1) != host):
        raise ValueError("Each nonempty subhalo must fit in a single FoF.")
    known = np.flatnonzero(central >= 0)
    if np.unique(central[known]).size != len(known):
        raise ValueError("A central subhalo must be unique to its FoF.")
    parent = np.full(len(subs), -1, dtype=np.intp)
    parent[sub.owner] = host
    assigned = parent[central[known]]
    if np.any((assigned >= 0) & (assigned != known)):
        raise ValueError("A central subhalo must belong to the specified FoF.")

    group = fof.lookup(query)
    child = sub.lookup(query)
    category = np.full(len(query), "outside", dtype="U9")
    category[query == -1] = "unknown"
    category[group >= 0] = "diffuse"
    bound = child >= 0
    main = central[group[bound]]
    category[bound] = np.where(main < 0, "unknown", np.where(child[bound] == main, "central", "satellite"))
    return ParticleMembership(query, group, child, category)


@dataclass(frozen=True, slots=True, eq=False)
class ZoomContamination:
    """Nearest low-resolution row and shell masses in physical kpc and Msol.

    Attributes
    ----------
    edges : SimArray
        Physical radial shell boundaries in kpc.
    nearest_row : int or None
        Input index of the nearest low-resolution particle, absent for a clean selection.
    nearest_radius : SimArray
        Distance in kpc, NaN when no contaminant is present.
    low_mass : SimArray
        Low-resolution mass per shell in Msol.
    high_mass : SimArray
        High-resolution mass per shell in Msol.
    low_over_high : ndarray
        Low-resolution mass divided by high-resolution mass.
    low_over_total : ndarray
        Low-resolution fraction of the combined mass.

    See Also
    --------
    zoom_contamination : Compute the shell masses and search the full selection.

    Notes
    -----
    Both ratios have NaN at zero denominator. A shell containing only low-resolution mass
    therefore has a defined total fraction of one but no finite low-to-high ratio.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import zoom_contamination
    >>> z = zoom_contamination([1.0], [2.0], [True], [0, 2])
    >>> assert np.isnan(z.low_over_high[0]) and z.low_over_total[0] == 1
    """

    edges: SimArray
    nearest_row: int | None
    nearest_radius: SimArray
    low_mass: SimArray
    high_mass: SimArray
    low_over_high: np.ndarray
    low_over_total: np.ndarray


def zoom_contamination(
    radii: ArrayLike, masses: ArrayLike, low_resolution: ArrayLike, edges: ArrayLike
) -> ZoomContamination:
    """Measure low-resolution contamination in a centred and wrapped selection.

    Parameters
    ----------
    radii : array-like
        Particle distances in physical kpc from a common centre.
    masses : array-like
        Nonnegative particle masses in solar masses.
    low_resolution : array-like of bool
        True for low-resolution members in the same row order.
    edges : array-like
        Increasing shell boundaries in kpc.

    Returns
    -------
    ZoomContamination
        Nearest contaminant row and distance, two mass sums and two dimensionless ratios per shell.

    See Also
    --------
    particle_membership : Check which host contains a contaminated row.

    Notes
    -----
    For low-resolution mass L and high-resolution mass H, the contamination measures are L/H and
    L/(L+H). Their denominators differ even in a shell containing only contaminants.

    Provide a boolean low-resolution flag for every particle. Bare radii and
    shell edges are physical kpc, bare masses are Msol. Shells include the
    lower edge and the last includes its upper edge. Ratios with zero
    denominators are NaN. The nearest low-resolution row uses the entire
    input selection with ties resolved in input order. Absence yields None
    and a NaN distance.

    Examples
    --------
    >>> from pynbodyext.properties import zoom_contamination
    >>> z = zoom_contamination([1, 2], [3, 1], [False, True], [0, 2])
    >>> assert z.nearest_row == 1 and z.low_over_total[0] == 0.25
    """
    r = column_values(radii, "radii", "kpc")
    mass = column_values(masses, "masses", "Msol")
    low = np.asarray(low_resolution)
    bounds, axis = sample_axis(edges, "kpc")
    if low.dtype.kind != "b" or np.ma.is_masked(low_resolution) or low.shape != r.shape or mass.shape != r.shape:
        raise ValueError("Provide one boolean resolution flag and one mass per radius.")
    if np.any(mass < 0) or np.any(r < 0) or bounds[0] < 0 or not np.isfinite(mass).all() or not np.isfinite(r).all():
        raise ValueError("Radii, masses and shell edges must be finite and nonnegative.")
    candidates = np.flatnonzero(low)
    nearest = int(candidates[r[candidates].argmin()]) if candidates.size else None
    distance = np.nan if nearest is None else r[nearest]
    index, _ = axis.assign(r)
    _, groups = group_rows(index, axis.nbins)
    lo, hi = np.zeros(axis.nbins), np.zeros(axis.nbins)
    for i, rows in enumerate(groups):
        flags = low[rows]
        lo[i] = math.fsum(mass[rows[flags]])
        hi[i] = math.fsum(mass[rows[~flags]])

    def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        return np.divide(numerator, denominator, out=np.full_like(lo, np.nan), where=denominator > 0)

    # An exact power-of-two rescaling keeps the total finite even at float64's limit.
    scale = np.where(np.maximum(lo, hi) > np.finfo(float).max / 2, 0.5, 1.0)

    return ZoomContamination(
        SimArray(bounds, "kpc"),
        nearest,
        SimArray(distance, "kpc"),
        SimArray(lo, "Msol"),
        SimArray(hi, "Msol"),
        ratio(lo, hi),
        ratio(lo * scale, hi * scale + lo * scale),
    )


@dataclass(frozen=True, slots=True)
class TracerParent:
    """Record an exact tracer-to-parent association in one frame.

    Missing parents have no family or row.

    Attributes
    ----------
    tracer_id : int
        Requested tracer identifier.
    parent_id : int
        Recorded parent particle identifier at this output.
    family : str or None
        Matching family, if found.
    row : int or None
        Zero-based row within that family when matched.
    fof : int or None
        Parent group index when a catalogue match exists.
    subhalo : int or None
        Bound subhalo index when assigned.
    category : str
        Parent classification, defaulting to unknown without membership labels.

    See Also
    --------
    map_tracer_parents : Locate each parent in the available families.

    Notes
    -----
    Particle transfer can change a tracer's parent between snapshots. A missing catalogue
    assignment is compatible with an exact particle match.

    Examples
    --------
    >>> from pynbodyext.properties import map_tracer_parents
    >>> (parent,) = map_tracer_parents([42], [8], {"gas": [7, 8]})
    >>> assert parent.family == "gas" and parent.row == 1 and parent.fof is None
    """

    tracer_id: int
    parent_id: int
    family: str | None
    row: int | None
    fof: int | None = None
    subhalo: int | None = None
    category: str = "unknown"


def map_tracer_parents(
    tracer_ids: ArrayLike,
    parent_ids: ArrayLike,
    particles: Mapping[str, ArrayLike],
    *,
    membership: Mapping[str, ParticleMembership] | None = None,
) -> tuple[TracerParent, ...]:
    """Join tracer IDs to parents, family-local rows and optional host labels.

    Parameters
    ----------
    tracer_ids : array-like of int
        Distinct tracer identifiers.
    parent_ids : array-like of int
        One parent ID per tracer, in query order.
    particles : mapping
        Family names to unique particle IDs for the same snapshot.
    membership : mapping, optional
        ParticleMembership per family in complete row order.

    Returns
    -------
    tuple of TracerParent
        One association per tracer. Missing parents have no row or family.

    See Also
    --------
    particle_membership : Supply catalogue host assignments.

    Notes
    -----
    The join tests exact integer equality. A reused parent ID in different families can make a
    queried association ambiguous and raises ValueError.

    Map family names to their integer particle ID vectors. Parent IDs share
    one namespace across families. Membership, if supplied, must cover the
    corresponding family in row order. Multiple tracers can share a parent.
    Keep every association, with no mass aggregation or inference of ancestry.

    Examples
    --------
    >>> from pynbodyext.properties import map_tracer_parents
    >>> a, b = map_tracer_parents([42, 99], [8, 9], {"gas": [7, 8]})
    >>> assert a.row == 1 and b.row is None
    """
    tracers = tuple(map(int, integer_ids(tracer_ids, "tracer_ids")))
    parents = tuple(map(int, integer_ids(parent_ids, "parent_ids")))
    if len(tracers) != len(parents) or len(set(tracers)) != len(tracers):
        raise ValueError("Each unique tracer needs one parent ID.")
    hosts = {} if membership is None else membership
    if not set(hosts).issubset(particles):
        raise ValueError("Membership contains an unknown particle family.")
    result = [TracerParent(t, p, None, None) for t, p in zip(tracers, parents, strict=True)]
    for name, ids in particles.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Family names must be nonempty strings.")
        rows, queries = match_ids(ids, parents)
        labels = hosts.get(name)
        if labels is not None and not np.array_equal(labels.rows, np.arange(len(integer_ids(ids, name)))):
            raise ValueError("Membership must follow all family rows in order.")
        for row, i in zip(rows, queries, strict=True):
            if result[i].family is not None:
                raise ValueError("Parent ID must be unique across particle families.")
            group = child = None
            category = "unknown"
            if labels is not None:
                group = int(labels.fof[row]) if labels.fof[row] >= 0 else None
                child = int(labels.subhalo[row]) if labels.subhalo[row] >= 0 else None
                category = str(labels.category[row])
            result[i] = TracerParent(tracers[i], parents[i], name, int(row), group, child, category)
    return tuple(result)
