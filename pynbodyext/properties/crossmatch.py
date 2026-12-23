"""Object correspondences from shared particle IDs or an external match table."""

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from pynbodyext.util.arrays import _id_array, match_ids

from ._catalogue import _identities

__all__ = ["CatalogueMatches", "CataloguePair", "crossmatch_catalogues", "external_matches"]


@dataclass(frozen=True, slots=True)
class CataloguePair:
    """One correspondence. Unknown overlap statistics and rankings are None."""

    left: Hashable
    right: Hashable
    shared: int | None = None
    left_fraction: float | None = None
    right_fraction: float | None = None
    left_best: bool | None = None
    right_best: bool | None = None
    left_tied: bool | None = None
    right_tied: bool | None = None

    @property
    def mutual_best(self) -> bool | None:
        """Both objects maximize the shared count for each other, including ties."""
        return self.left_best and self.right_best


@dataclass(frozen=True, slots=True)
class CatalogueMatches:
    """Pairs, explicitly unmatched objects, and provenance for external matches."""

    pairs: tuple[CataloguePair, ...]
    unmatched_left: tuple[Hashable, ...]
    unmatched_right: tuple[Hashable, ...]
    source: str | None = None
    version: str | None = None


def _unmatched(keys: tuple[Hashable, ...], matched: Iterable[Hashable]) -> tuple[Hashable, ...]:
    seen = set(matched)
    return tuple(key for key in keys if key not in seen)


def external_matches(
    pairs: Iterable[tuple[Hashable, Hashable]],
    *,
    left_ids: Iterable[Hashable],
    right_ids: Iterable[Hashable],
    source: str,
    version: str,
) -> CatalogueMatches:
    """Import rows of a versioned table between independent ID namespaces.

    Supply both full domains, including unmatched objects. Preserve the
    input keys and pair order, and permit many-to-many correspondences.
    Source and version must identify the exact table used. External links
    make no claim about shared particle counts or directional preferences.
    """
    if not all(isinstance(label, str) and label.strip() for label in (source, version)):
        raise ValueError("Provide a nonempty source and version.")
    a, b = tuple(left_ids), tuple(right_ids)
    left, right = set(_identities(a, len(a))), set(_identities(b, len(b)))
    links: dict[tuple[Hashable, Hashable], CataloguePair] = {}
    for i, j in pairs:
        if i not in left or j not in right:
            raise ValueError("External pair outside the declared catalogue domains.")
        if (i, j) in links:
            raise ValueError("Duplicate external pair.")
        links[i, j] = CataloguePair(i, j)
    result = tuple(links.values())
    return CatalogueMatches(
        result, _unmatched(a, (p.left for p in result)), _unmatched(b, (p.right for p in result)), source, version
    )


def _members(catalogue: Mapping[Hashable, ArrayLike]) -> tuple[tuple[Hashable, ...], np.ndarray, np.ndarray]:
    keys = _identities(catalogue, len(catalogue))
    chunks = []
    for key in keys:
        values = _id_array(catalogue[key], "particle IDs")
        if values.size and (int(values.min()) < 0 or int(values.max()) > 2**64 - 1):
            raise ValueError("Expected particle IDs in the unsigned 64-bit range.")
        chunks.append(values.astype(np.uint64, copy=False))
    ids = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint64)
    sizes = np.fromiter(map(len, chunks), dtype=np.intp, count=len(keys))
    return keys, ids, sizes


def _rank(rows: np.ndarray, shared: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    maximum = np.zeros(size, dtype=shared.dtype)
    np.maximum.at(maximum, rows, shared)
    best = shared == maximum[rows]
    ties = np.bincount(rows[best], minlength=size) > 1
    return best, best & ties[rows]


def crossmatch_catalogues(left: Mapping[Hashable, ArrayLike], right: Mapping[Hashable, ArrayLike]) -> CatalogueMatches:
    """Compare exclusive object memberships in one shared particle ID namespace.

    Map each unique object key to a vector of nonnegative integer particle IDs.
    Each particle can belong to at most one object per side and occur once.
    Only positive intersections produce pairs, in input catalogue order.
    Fractions use the whole membership of each object as the denominator.
    Each direction ranks by shared count, retaining all tied maxima. For
    unique reciprocal matches require mutual_best and neither tie flag.

    Memory scales with the members and nonempty intersections. No allocation
    depends on the largest ID or the Cartesian product of catalogues.
    """
    a, first, sizes_a = _members(left)
    b, second, sizes_b = _members(right)
    source, query = match_ids(first, second)
    if np.unique(second).size != len(second):
        raise ValueError("Particle IDs must be unique on each side.")
    if not source.size:
        return CatalogueMatches((), a, b)
    rows = np.repeat(np.arange(len(a)), sizes_a)[source]
    cols = np.repeat(np.arange(len(b)), sizes_b)[query]
    occupied, shared = np.unique(np.column_stack((rows, cols)), axis=0, return_counts=True)
    left_best, left_tied = _rank(occupied[:, 0], shared, len(a))
    right_best, right_tied = _rank(occupied[:, 1], shared, len(b))
    pairs = tuple(
        CataloguePair(
            a[i],
            b[j],
            int(shared[n]),
            float(shared[n] / sizes_a[i]),
            float(shared[n] / sizes_b[j]),
            bool(left_best[n]),
            bool(right_best[n]),
            bool(left_tied[n]),
            bool(right_tied[n]),
        )
        for n, (i, j) in enumerate(occupied)
    )
    return CatalogueMatches(pairs, _unmatched(a, (p.left for p in pairs)), _unmatched(b, (p.right for p in pairs)))
