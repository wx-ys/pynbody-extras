"""Capture save provenance without loading optional database dependencies."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.interfaces import SavedInput
from pynbodyext.calculate.store.identity import sim_identity_key

from .sim_identity import _effective_identity, _is_file_name, _unverified_copy, snapshot_identity

if TYPE_CHECKING:
    from .sim_identity import SimIdentityProvider


@dataclass(frozen=True, slots=True)
class ParticleOverlap:
    """Distinct particle counts and exact sequence equality for two inputs on one root."""

    left_count: int
    right_count: int
    intersection_count: int
    same_sequence: bool

    @property
    def left_fraction(self) -> float | None:
        """Fraction of the left selection also present on the right."""
        return self.intersection_count / self.left_count if self.left_count else None

    @property
    def right_fraction(self) -> float | None:
        """Fraction of the right selection also present on the left."""
        return self.intersection_count / self.right_count if self.right_count else None

    @property
    def is_subset(self) -> bool:
        """Whether every particle on the left occurs on the right, including equality."""
        return self.intersection_count == self.left_count

    @property
    def is_superset(self) -> bool:
        """Whether every particle on the right occurs on the left, including equality."""
        return self.intersection_count == self.right_count


def validate_particle_space(desc: SavedInput) -> None:
    """Check a root count and strict, root-relative particle indices."""
    if type(desc.root_count) is not int or desc.root_count < 0:
        raise ValueError("invalid root particle count")
    if desc.indices is not None and any(type(i) is not int or not 0 <= i < desc.root_count for i in desc.indices):
        raise ValueError("invalid particle selection indices outside the captured root")


def particle_overlap(left: SavedInput, right: SavedInput) -> ParticleOverlap:
    """Compare exact memberships without expanding the root or reading any particles."""
    if sim_identity_key(left.root_signature) != sim_identity_key(right.root_signature):
        raise ValueError("particle overlap requires the same root snapshot and revision")
    if left.root_count != right.root_count:
        raise ValueError("root particle counts differ")
    validate_particle_space(left)
    validate_particle_space(right)
    a, b = left.indices, right.indices
    if a == b:
        count = left.root_count if a is None else len(set(a))
        return ParticleOverlap(count, count, count, True)
    if a is not None and b is not None:
        first, second = set(a), set(b)
        return ParticleOverlap(len(first), len(second), len(first & second), False)

    # A complete snapshot represents the canonical sequence 0..n-1 implicitly.
    n = left.root_count
    view = a if a is not None else b
    assert view is not None
    count = len(set(view))
    same = len(view) == n and all(i == index for i, index in enumerate(view))
    return ParticleOverlap(n if a is None else count, n if b is None else count, count, same)


def capture_input(sim: Any, provider: SimIdentityProvider = snapshot_identity) -> SavedInput:
    """Freeze input identity, selection and unit convention before DAG transforms."""
    root = getattr(sim, "ancestor", sim)
    signature = _effective_identity(sim, provider)
    root_signature = signature if root is sim else _effective_identity(root, provider)
    filename = None if _unverified_copy(root) else getattr(root, "filename", None)
    location = os.path.abspath(os.fspath(filename)) if filename is not None and _is_file_name(filename) else None
    indices = None if root is sim else tuple(int(i) for i in sim.get_index_list(root))
    basis = tuple(str(unit) for unit in (getattr(root, "_autoconvert", None) or ())[:3])
    return SavedInput(signature, root_signature, location, len(root), indices, basis)


def try_capture_input(sim: Any, provider: SimIdentityProvider) -> SavedInput | None:
    """Pure calculations can accept inputs without a replayable root address."""
    try:
        return capture_input(sim, provider)
    except (AttributeError, TypeError):
        return None
