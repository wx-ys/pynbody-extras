"""Family-local catalogue membership, zoom contamination and tracer parents."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from pynbody.array import SimArray

from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import _id_array, match_ids

from ._catalogue import _array, _axis, _group_rows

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
    """Family rows, FoF and subhalo catalogue indices, and particle classes."""

    rows: np.ndarray
    fof: np.ndarray
    subhalo: np.ndarray
    category: np.ndarray

    def clean(self, fof: int | None = None) -> np.ndarray:
        """Keep known nonsatellites, optionally restricting to a particular FoF."""
        mask = (self.category != "satellite") & (self.category != "unknown")
        if fof is not None:
            mask &= self.fof == as_integer(fof, "fof", 0)
        return mask


def _indices(values: ArrayLike, name: str, minimum: int, maximum: int) -> np.ndarray:
    raw = _id_array(values, name)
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

    All offsets and lengths refer to the same complete particle family.
    Nonempty ranges are half open. Zero lengths are ignored, including
    repeated offsets. Catalogue IDs are input row numbers. Supply the
    designated central subhalo row for every FoF, using -1 when unknown.
    Query rows can repeat, and -1 denotes an unavailable particle.

    The classes are central, satellite, diffuse (FoF only), outside (no
    FoF), and unknown (missing row or ambiguous central status). Absent
    catalogue indices are -1. Every populated subhalo must be fully
    contained in one FoF.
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
    """Nearest low-resolution row and shell masses in physical kpc and Msol."""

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

    Provide a boolean low-resolution flag for every particle. Bare radii and
    shell edges are physical kpc, bare masses are Msol. Shells include the
    lower edge and the last includes its upper edge. Ratios with zero
    denominators are NaN. The nearest low-resolution row uses the entire
    input selection with ties resolved in input order. Absence yields None
    and a NaN distance.
    """
    r = _array(radii, "radii", "kpc")
    mass = _array(masses, "masses", "Msol")
    low = np.asarray(low_resolution)
    bounds, axis = _axis(edges, "kpc")
    if low.dtype.kind != "b" or np.ma.is_masked(low_resolution) or low.shape != r.shape or mass.shape != r.shape:
        raise ValueError("Provide one boolean resolution flag and one mass per radius.")
    if np.any(mass < 0) or np.any(r < 0) or bounds[0] < 0 or not np.isfinite(mass).all() or not np.isfinite(r).all():
        raise ValueError("Radii, masses and shell edges must be finite and nonnegative.")
    candidates = np.flatnonzero(low)
    nearest = int(candidates[r[candidates].argmin()]) if candidates.size else None
    distance = np.nan if nearest is None else r[nearest]
    index, _ = axis.assign(r)
    _, groups = _group_rows(index, axis.nbins)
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
    """Exact association in one frame. Missing parents have no family or row."""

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

    Map family names to their integer particle ID vectors. Parent IDs share
    one namespace across families. Membership, if supplied, must cover the
    corresponding family in row order. Multiple tracers can share a parent.
    Keep every association, with no mass aggregation or inference of ancestry.
    """
    tracers = tuple(map(int, _id_array(tracer_ids, "tracer_ids")))
    parents = tuple(map(int, _id_array(parent_ids, "parent_ids")))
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
        if labels is not None and not np.array_equal(labels.rows, np.arange(len(_id_array(ids, name)))):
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
