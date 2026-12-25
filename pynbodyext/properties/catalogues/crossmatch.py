"""Object correspondences from shared particle IDs or an external match table."""

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from pynbodyext.properties._catalogue import _identities
from pynbodyext.util._module_aliases import legacy_names as _legacy_names
from pynbodyext.util.arrays import _id_array, match_ids

__all__ = ["CatalogueMatches", "CataloguePair", "crossmatch_catalogues", "external_matches"]


@dataclass(frozen=True, slots=True)
class CataloguePair:
    """Record a correspondence between objects in two catalogues.

    Unknown overlap statistics and rankings are None.

    Attributes
    ----------
    left : hashable
        Object identity in the first catalogue.
    right : hashable
        Corresponding identity in the second catalogue.
    shared : int or None
        Number of common particle IDs.
    left_fraction : float or None
        Shared count divided by left membership size.
    right_fraction : float or None
        Shared count divided by right membership size.
    left_best : bool or None
        Attains the largest overlap among partners of the left object.
    right_best : bool or None
        Attains the largest overlap among partners of the right object.
    left_tied : bool or None
        Shares the left object's maximum with another pair.
    right_tied : bool or None
        Shares the right object's maximum with another pair.

    See Also
    --------
    crossmatch_catalogues : Compute overlaps and rank every positive intersection.

    Notes
    -----
    A mutual_best pair can share first place. Check both tie flags before treating it as a
    unique reciprocal identification. Externally provided links lack overlap statistics.

    Examples
    --------
    >>> from pynbodyext.properties import crossmatch_catalogues
    >>> links = crossmatch_catalogues({"A": [1, 2]}, {"B": [1], "C": [2]})
    >>> assert all(p.mutual_best and p.left_tied for p in links.pairs)
    """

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
        """Both objects maximize the shared count for each other, including ties.

        Notes
        -----
        The shared particle count must be maximal for both endpoints.
        Ties qualify, so check left_tied and right_tied before assuming
        uniqueness. External links without overlap rankings return None.

        Examples
        --------
        >>> from pynbodyext.properties import crossmatch_catalogues
        >>> pairs = crossmatch_catalogues({"a": [1, 2]}, {"b": [1], "c": [2]}).pairs
        >>> assert len(pairs) == 2 and all(p.mutual_best and p.left_tied for p in pairs)
        """
        return self.left_best and self.right_best


@dataclass(frozen=True, slots=True)
class CatalogueMatches:
    """Pairs, explicitly unmatched objects, and provenance for external matches.

    Attributes
    ----------
    pairs : tuple of CataloguePair
        Reported correspondences, possibly several per object.
    unmatched_left : tuple
        Left identities with no partner.
    unmatched_right : tuple
        Right identities with no partner.
    source : str or None
        Provider of an external matching table.
    version : str or None
        External table version when supplied.

    See Also
    --------
    external_matches : Preserve supplied pairs and their provenance.
    crossmatch_catalogues : Derive links from shared membership.

    Notes
    -----
    Treat unpaired objects separately when calculating completeness. Counting pairs overcounts
    objects involved in a split.

    Examples
    --------
    >>> from pynbodyext.properties import external_matches
    >>> links = external_matches([("A", 3)], left_ids=["A", "B"], right_ids=[3], source="mock", version="1")
    >>> assert links.unmatched_left == ("B",) and links.version == "1"
    """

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

    Parameters
    ----------
    pairs : iterable of pairs
        Ordered links between left and right object identifiers.
    left_ids : iterable
        Complete set of left catalogue keys in catalogue order.
    right_ids : iterable
        Complete set of right catalogue keys in catalogue order.
    source : str
        Origin of the cross-identification table.
    version : str
        Revision of that table.

    Returns
    -------
    CatalogueMatches
        Pairs with unknown overlap statistics, unmatched keys on both sides and supplied provenance.

    See Also
    --------
    crossmatch_catalogues : Infer links from exclusive particle memberships instead.

    Notes
    -----
    An unmatched set is the supplied domain minus the corresponding projection of the pair
    table. Its meaning depends on the completeness of the external match.

    Supply both full domains, including unmatched objects. Preserve the
    input keys and pair order, and permit many-to-many correspondences.
    Source and version must identify the exact table used. External links
    make no claim about shared particle counts or directional preferences.

    Examples
    --------
    >>> from pynbodyext.properties import external_matches
    >>> links = external_matches([("A", 3)], left_ids=["A", "B"], right_ids=[3], source="mock", version="1")
    >>> assert links.unmatched_left == ("B",) and links.pairs[0].shared is None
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

    Parameters
    ----------
    left : mapping
        Object identifiers to distinct particle IDs in the first catalogue.
    right : mapping
        Independent object labels with members in the same particle namespace.

    Returns
    -------
    CatalogueMatches
        Each ``pair`` in ``links.pairs`` gives ``left`` and ``right`` object
        keys, ``shared`` count, ``left_fraction`` and ``right_fraction``.
        ``pair.mutual_best`` requires both ``left_best`` and ``right_best``
        and allows ties. Reject ``pair.left_tied`` or ``pair.right_tied``
        for a unique reciprocal match. ``links.unmatched_left`` and
        ``links.unmatched_right`` list objects with no positive overlap.

    See Also
    --------
    CataloguePair : Inspect the directional ranks and overlap statistics.
    external_matches : Record a supplied correspondence without shared particle IDs.

    Notes
    -----
    For objects A and B the two fractions are |A intersect B| divided by |A| and |B|
    respectively. A high fraction in only one direction can identify a subset.

    Map each unique object key to a vector of nonnegative integer particle IDs.
    Each particle can belong to at most one object per side and occur once.
    Only positive intersections produce pairs, in input catalogue order.
    Fractions use the whole membership of each object as the denominator.
    Each direction ranks by shared count, retaining all tied maxima.
    A left tie means several right objects share the maximum for this
    left object, and conversely for a right tie. A unique maximum can
    still have low overlap. Inspect both fractions for match quality.

    Memory scales with the members and nonempty intersections. No allocation
    depends on the largest ID or the Cartesian product of catalogues.

    Examples
    --------
    A splits between X and Y. X also has equal overlap with A and B.
    Only C and Z are each other's unique best partners.

    >>> from pynbodyext.properties import crossmatch_catalogues
    >>> left = {"A": [1, 2], "B": [3], "C": [4, 5], "D": [6]}
    >>> right = {"X": [1, 3], "Y": [2], "Z": [5]}
    >>> links = crossmatch_catalogues(left, right)
    >>> first = links.pairs[0]
    >>> assert first.mutual_best and first.left_tied and first.right_tied
    >>> unique = [p for p in links.pairs if p.mutual_best and not p.left_tied and not p.right_tied]
    >>> (pair,) = unique
    >>> assert (pair.left, pair.right) == ("C", "Z")
    >>> assert (pair.shared, pair.left_fraction, pair.right_fraction) == (1, 0.5, 1)
    >>> assert links.unmatched_left == ("D",)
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


_legacy_names(__name__)
